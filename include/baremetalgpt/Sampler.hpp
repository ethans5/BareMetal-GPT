#pragma once

/// @file Sampler.hpp
/// @brief Sampling strategies for next-token generation in BareMetal-GPT (Phase 5).
///
/// Implements standard sampling policies used in autoregressive language models:
///   - Greedy sampling (Argmax / Temperature = 0)
///   - Temperature scaling (logits / T)
///   - Top-K filtering (keep top K logits, mask others with -inf)
///   - Top-P / Nucleus sampling (keep smallest set of tokens with cumulative prob >= p)
///   - Stochastic multinomial sampling with reproducible random number generator (std::mt19937)

#include "baremetalgpt/Tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace bmgpt {

/// @struct SamplingConfig
/// @brief Hyperparameters controlling the token sampling behavior.
struct SamplingConfig {
    float    temperature = 1.0f;  ///< Temperature scaling. <= 0.0f implies greedy argmax.
    size_t   top_k       = 0;     ///< Top-K filtering. 0 or >= vocab_size disables it. 1 implies greedy.
    float    top_p       = 1.0f;  ///< Top-P (nucleus) filtering in (0.0, 1.0]. 1.0f disables it.
    uint64_t seed        = 42;    ///< Initial PRNG seed for reproducible generation.

    /// @brief Preset configuration for purely deterministic greedy argmax sampling.
    static SamplingConfig greedy() noexcept {
        SamplingConfig cfg;
        cfg.temperature = 0.0f;
        cfg.top_k       = 1;
        cfg.top_p       = 1.0f;
        cfg.seed        = 0;
        return cfg;
    }
};

/// @class Sampler
/// @brief Generates next-token predictions from logits using configured sampling policies.
class Sampler {
public:
    // ── Constructors ─────────────────────────────────────────────────────────

    /// @brief Construct a Sampler with an initial random seed.
    /// @param seed  PRNG seed (default: 42).
    explicit Sampler(uint64_t seed = 42);

    // ── Sampling Methods ─────────────────────────────────────────────────────

    /// @brief Sample a next-token ID from a logits tensor.
    ///
    /// Accepts logits of shape [vocab_size] or [T, vocab_size]. When a 2-D tensor
    /// is provided, sampling is performed on the last token row (T - 1).
    ///
    /// @param logits  Tensor of unnormalized logits [vocab_size] or [T, vocab_size].
    /// @param config  Sampling parameters (temperature, top_k, top_p).
    /// @return        Selected token ID in [0, vocab_size).
    /// @throws std::invalid_argument if logits is not 1-D or 2-D, or is empty.
    int32_t sample(const Tensor& logits, const SamplingConfig& config);

    /// @brief Sample directly from a contiguous slice of float logits.
    /// @param logits_data  Pointer to the contiguous array of logits.
    /// @param vocab_size   Number of tokens in the vocabulary slice.
    /// @param config       Sampling parameters.
    /// @return             Selected token ID in [0, vocab_size).
    int32_t sample_slice(const float* logits_data, size_t vocab_size, const SamplingConfig& config);

    /// @brief Deterministic greedy argmax selection from a logits tensor.
    /// @param logits  Tensor of unnormalized logits [vocab_size] or [T, vocab_size].
    /// @return        Token ID with the maximum logit value.
    static int32_t argmax(const Tensor& logits);

    /// @brief Deterministic greedy argmax selection from a raw array.
    /// @param data  Contiguous array of floats.
    /// @param n     Number of elements.
    /// @return      Index of the maximum element.
    static int32_t argmax(const float* data, size_t n);

    // ── PRNG State Management ────────────────────────────────────────────────

    /// @brief Re-seed the internal random number generator.
    void set_seed(uint64_t seed) noexcept;

private:
    std::mt19937_64 rng_;  ///< 64-bit Mersenne Twister engine for high-quality randomness
};

} // namespace bmgpt
