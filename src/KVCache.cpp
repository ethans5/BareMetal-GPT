/// @file KVCache.cpp
/// @brief Implementation of Key-Value Cache (Phase 5 — Tâche 3).

#include "baremetalgpt/KVCache.hpp"

#include <algorithm>
#include <cstring>

namespace bmgpt {

// ── LayerKVCache ─────────────────────────────────────────────────────────────

void LayerKVCache::reset() noexcept
{
    k_.clear();
    v_.clear();
    seq_len_ = 0;
}

void LayerKVCache::reserve(size_t max_tokens, size_t d_model)
{
    const size_t cap = max_tokens * d_model;
    k_.reserve(cap);
    v_.reserve(cap);
}

void LayerKVCache::append(const float* new_k, const float* new_v, size_t num_tokens, size_t d_model)
{
    if (num_tokens == 0 || new_k == nullptr || new_v == nullptr) {
        return;
    }

    const size_t elements = num_tokens * d_model;
    const size_t old_size = k_.size();

    k_.resize(old_size + elements);
    v_.resize(old_size + elements);

    std::memcpy(k_.data() + old_size, new_k, elements * sizeof(float));
    std::memcpy(v_.data() + old_size, new_v, elements * sizeof(float));

    seq_len_ += num_tokens;
}

// ── KVCache ──────────────────────────────────────────────────────────────────

KVCache::KVCache(size_t n_layers)
    : layers_(n_layers)
{
}

void KVCache::resize(size_t n_layers)
{
    layers_.resize(n_layers);
}

void KVCache::reset() noexcept
{
    for (auto& l : layers_) {
        l.reset();
    }
}

void KVCache::reserve(size_t max_tokens, size_t d_model)
{
    for (auto& l : layers_) {
        l.reserve(max_tokens, d_model);
    }
}

} // namespace bmgpt
