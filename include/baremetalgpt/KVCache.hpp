#pragma once

/// @file KVCache.hpp
/// @brief Key-Value Cache for autoregressive generation in BareMetal-GPT (Phase 5).
///
/// In standard causal self-attention, generating token T+1 normally requires recomputing
/// the attention projections Q, K, V for all preceding tokens 0..T, costing O(T^2).
///
/// By storing the K and V projection representations for previous tokens in a cache:
///   - Only the new token (length 1) is projected to Q, K_new, V_new.
///   - K_new and V_new are appended to the cache.
///   - The single query Q attends over all cached keys and values.
/// This reduces the per-step generation cost from O(T^2) to O(T).

#include <cstddef>
#include <vector>

namespace bmgpt {

/// @class LayerKVCache
/// @brief Manages the cached Key and Value tensors for a single Transformer block.
class LayerKVCache {
public:
    LayerKVCache() = default;

    /// @brief Clear the cached keys and values for this layer.
    void reset() noexcept;

    /// @brief Pre-allocate memory capacity for up to max_tokens of size d_model.
    void reserve(size_t max_tokens, size_t d_model);

    /// @brief Append newly computed keys and values.
    /// @param new_k       Pointer to contiguous new K data [num_tokens, d_model].
    /// @param new_v       Pointer to contiguous new V data [num_tokens, d_model].
    /// @param num_tokens  Number of newly processed tokens (typically 1 during decode).
    /// @param d_model     Model embedding dimension.
    void append(const float* new_k, const float* new_v, size_t num_tokens, size_t d_model);

    /// @brief Current number of cached token positions.
    size_t seq_len() const noexcept { return seq_len_; }

    /// @brief Read-only pointer to cached Keys buffer [seq_len, d_model].
    const float* k_data() const noexcept { return k_.data(); }

    /// @brief Read-only pointer to cached Values buffer [seq_len, d_model].
    const float* v_data() const noexcept { return v_.data(); }

private:
    std::vector<float> k_;        ///< Cached Keys [seq_len * d_model]
    std::vector<float> v_;        ///< Cached Values [seq_len * d_model]
    size_t             seq_len_ = 0;
};

/// @class KVCache
/// @brief Container holding LayerKVCache instances for all layers of a model.
class KVCache {
public:
    /// @brief Default constructor.
    KVCache() = default;

    /// @brief Construct a cache with a specific number of Transformer layers.
    explicit KVCache(size_t n_layers);

    /// @brief Resize the cache to hold n_layers.
    void resize(size_t n_layers);

    /// @brief Clear all cached tokens across all layers.
    void reset() noexcept;

    /// @brief Pre-allocate memory capacity across all layers.
    void reserve(size_t max_tokens, size_t d_model);

    /// @brief Number of layers managed by this cache.
    size_t n_layers() const noexcept { return layers_.size(); }

    /// @brief Number of tokens currently cached (based on layer 0).
    size_t seq_len() const noexcept {
        return layers_.empty() ? 0 : layers_[0].seq_len();
    }

    /// @brief Access the cache for layer i.
    LayerKVCache& layer(size_t i) { return layers_.at(i); }

    /// @brief Read-only access to the cache for layer i.
    const LayerKVCache& layer(size_t i) const { return layers_.at(i); }

private:
    std::vector<LayerKVCache> layers_;
};

} // namespace bmgpt
