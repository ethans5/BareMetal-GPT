/// @file Sampler.cpp
/// @brief Implementation of next-token sampling policies (Phase 5 — Tâche 2).

#include "baremetalgpt/Sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bmgpt {

// ── Constructor & Seed ───────────────────────────────────────────────────────

Sampler::Sampler(uint64_t seed)
    : rng_(seed)
{
}

void Sampler::set_seed(uint64_t seed) noexcept
{
    rng_.seed(seed);
}

// ── Static Argmax Helpers ────────────────────────────────────────────────────

int32_t Sampler::argmax(const float* data, size_t n)
{
    if (n == 0 || data == nullptr) {
        throw std::invalid_argument("Sampler::argmax: empty data slice");
    }
    const float* max_it = std::max_element(data, data + n);
    return static_cast<int32_t>(std::distance(data, max_it));
}

int32_t Sampler::argmax(const Tensor& logits)
{
    if (logits.numel() == 0) {
        throw std::invalid_argument("Sampler::argmax: empty logits tensor");
    }
    if (logits.ndim() == 1) {
        return argmax(logits.data(), logits.size(0));
    }
    if (logits.ndim() == 2) {
        const size_t T = logits.size(0);
        const size_t vocab_size = logits.size(1);
        if (T == 0 || vocab_size == 0) {
            throw std::invalid_argument("Sampler::argmax: logits dimension size is zero");
        }
        const float* last_row = logits.data() + (T - 1) * vocab_size;
        return argmax(last_row, vocab_size);
    }
    throw std::invalid_argument(
        "Sampler::argmax: expected 1-D or 2-D tensor, got ndim=" + std::to_string(logits.ndim()));
}

// ── Main Sample Methods ──────────────────────────────────────────────────────

int32_t Sampler::sample(const Tensor& logits, const SamplingConfig& config)
{
    if (logits.numel() == 0) {
        throw std::invalid_argument("Sampler::sample: empty logits tensor");
    }

    const float* slice_ptr = nullptr;
    size_t vocab_size = 0;

    if (logits.ndim() == 1) {
        vocab_size = logits.size(0);
        slice_ptr = logits.data();
    } else if (logits.ndim() == 2) {
        const size_t T = logits.size(0);
        vocab_size = logits.size(1);
        if (T == 0 || vocab_size == 0) {
            throw std::invalid_argument("Sampler::sample: logits dimension size is zero");
        }
        slice_ptr = logits.data() + (T - 1) * vocab_size;
    } else {
        throw std::invalid_argument(
            "Sampler::sample: expected 1-D or 2-D tensor, got ndim=" + std::to_string(logits.ndim()));
    }

    return sample_slice(slice_ptr, vocab_size, config);
}

int32_t Sampler::sample_slice(const float* logits_data, size_t vocab_size, const SamplingConfig& config)
{
    if (vocab_size == 0 || logits_data == nullptr) {
        throw std::invalid_argument("Sampler::sample_slice: empty vocab_size or null data");
    }

    // 1. Greedy mode: if temperature <= 0 or top_k == 1
    if (config.temperature <= 0.0f || config.top_k == 1) {
        return argmax(logits_data, vocab_size);
    }

    // 2. Temperature scaling: z_i = logits_i / T
    const float inv_temp = 1.0f / config.temperature;
    std::vector<float> scaled_logits(vocab_size);
    for (size_t i = 0; i < vocab_size; ++i) {
        scaled_logits[i] = logits_data[i] * inv_temp;
    }

    // 3. Top-K filtering
    if (config.top_k > 0 && config.top_k < vocab_size) {
        // Collect indices
        std::vector<size_t> indices(vocab_size);
        std::iota(indices.begin(), indices.end(), 0);

        // Partition so that top_k elements with highest scaled_logits are at front
        std::nth_element(
            indices.begin(),
            indices.begin() + config.top_k,
            indices.end(),
            [&scaled_logits](size_t a, size_t b) {
                return scaled_logits[a] > scaled_logits[b];
            });

        // Set all elements beyond top_k to -infinity
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (size_t i = config.top_k; i < vocab_size; ++i) {
            scaled_logits[indices[i]] = neg_inf;
        }
    }

    // 4. Stable Softmax over unmasked logits
    float max_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocab_size; ++i) {
        if (scaled_logits[i] > max_val) {
            max_val = scaled_logits[i];
        }
    }

    // Guard against all logits being -infinity (should not happen, but safe)
    if (std::isinf(max_val) && max_val < 0.0f) {
        return 0;
    }

    std::vector<float> probs(vocab_size, 0.0f);
    double sum_exp = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        if (scaled_logits[i] > -std::numeric_limits<float>::infinity()) {
            float exp_val = std::exp(scaled_logits[i] - max_val);
            probs[i] = exp_val;
            sum_exp += exp_val;
        }
    }

    const float inv_sum = static_cast<float>(1.0 / sum_exp);
    for (size_t i = 0; i < vocab_size; ++i) {
        probs[i] *= inv_sum;
    }

    // 5. Top-P (Nucleus) filtering
    if (config.top_p > 0.0f && config.top_p < 1.0f) {
        // Create (index, probability) pairs for non-zero probabilities
        std::vector<std::pair<size_t, float>> cand;
        cand.reserve(vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) {
            if (probs[i] > 0.0f) {
                cand.emplace_back(i, probs[i]);
            }
        }

        // Sort candidates in descending order of probability
        std::sort(
            cand.begin(),
            cand.end(),
            [](const std::pair<size_t, float>& a, const std::pair<size_t, float>& b) {
                return a.second > b.second;
            });

        // Accumulate until reaching or exceeding top_p (always keeping at least 1 candidate)
        float cumsum = 0.0f;
        size_t cutoff = 0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cumsum += cand[i].second;
            cutoff = i + 1;
            if (cumsum >= config.top_p) {
                break;
            }
        }

        // Zero out probabilities of candidates beyond cutoff
        std::vector<float> new_probs(vocab_size, 0.0f);
        float new_sum = 0.0f;
        for (size_t i = 0; i < cutoff; ++i) {
            new_probs[cand[i].first] = cand[i].second;
            new_sum += cand[i].second;
        }

        // Renormalize
        const float renorm = (new_sum > 0.0f) ? (1.0f / new_sum) : 1.0f;
        for (size_t i = 0; i < cutoff; ++i) {
            new_probs[cand[i].first] *= renorm;
        }
        probs = std::move(new_probs);
    }

    // 6. Stochastic sampling with PRNG
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);

    float cumulative = 0.0f;
    for (size_t i = 0; i < vocab_size; ++i) {
        if (probs[i] > 0.0f) {
            cumulative += probs[i];
            if (r <= cumulative) {
                return static_cast<int32_t>(i);
            }
        }
    }

    // Fallback on rounding inaccuracy: return last non-zero candidate or argmax
    for (int64_t i = static_cast<int64_t>(vocab_size) - 1; i >= 0; --i) {
        if (probs[static_cast<size_t>(i)] > 0.0f) {
            return static_cast<int32_t>(i);
        }
    }
    return argmax(logits_data, vocab_size);
}

} // namespace bmgpt
