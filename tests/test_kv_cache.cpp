/// @file test_kv_cache.cpp
/// @brief Numerical validation and unit tests for bmgpt::KVCache (Phase 5 — Tâche 3).

#include "baremetalgpt/KVCache.hpp"
#include "baremetalgpt/Model.hpp"
#include "baremetalgpt/WeightLoader.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#ifndef WEIGHTS_DIR
#  error "WEIGHTS_DIR must be defined via target_compile_definitions"
#endif

#define XSTR(x) STR(x)
#define STR(x)  #x

static const std::string kWeightsDir   = XSTR(WEIGHTS_DIR);
static const std::string kMicroWeights = kWeightsDir + "/micro_gpt2_weights.safetensors";

static bmgpt::ModelConfig micro_config()
{
    bmgpt::ModelConfig cfg;
    cfg.n_layers       = 2;
    cfg.n_heads        = 2;
    cfg.d_model        = 64;
    cfg.vocab_size     = 256;
    cfg.context_length = 64;
    cfg.d_ff           = 256;
    cfg.eps            = 1e-5f;
    return cfg;
}

// ── Basic Structure & Reset Tests ────────────────────────────────────────────

TEST(KVCacheTest, StructureAndReset) {
    bmgpt::LayerKVCache layer_cache;
    EXPECT_EQ(layer_cache.seq_len(), 0u);

    const size_t d_model = 4;
    std::vector<float> k1 = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> v1 = {5.0f, 6.0f, 7.0f, 8.0f};

    layer_cache.append(k1.data(), v1.data(), 1, d_model);
    EXPECT_EQ(layer_cache.seq_len(), 1u);
    EXPECT_EQ(layer_cache.k_data()[0], 1.0f);
    EXPECT_EQ(layer_cache.v_data()[3], 8.0f);

    std::vector<float> k2 = {0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<float> v2 = {0.5f, 0.6f, 0.7f, 0.8f};
    layer_cache.append(k2.data(), v2.data(), 1, d_model);
    EXPECT_EQ(layer_cache.seq_len(), 2u);
    EXPECT_EQ(layer_cache.k_data()[4], 0.1f);
    EXPECT_EQ(layer_cache.v_data()[7], 0.8f);

    layer_cache.reset();
    EXPECT_EQ(layer_cache.seq_len(), 0u);
}

TEST(KVCacheTest, MultiLayerKVCache) {
    bmgpt::KVCache cache(2);
    EXPECT_EQ(cache.n_layers(), 2u);
    EXPECT_EQ(cache.seq_len(), 0u);

    std::vector<float> k = {1.f, 2.f};
    std::vector<float> v = {3.f, 4.f};
    cache.layer(0).append(k.data(), v.data(), 1, 2);
    cache.layer(1).append(k.data(), v.data(), 1, 2);

    EXPECT_EQ(cache.seq_len(), 1u);

    cache.reset();
    EXPECT_EQ(cache.seq_len(), 0u);
    EXPECT_EQ(cache.layer(0).seq_len(), 0u);
    EXPECT_EQ(cache.layer(1).seq_len(), 0u);
}

// ── Strict Numerical Equivalence Test ────────────────────────────────────────

TEST(KVCacheNumerical, TokenByTokenMatchesFullForward) {
    bmgpt::WeightLoader loader(kMicroWeights);
    bmgpt::Model        model(loader, micro_config());

    // Canonical test sequence of 4 tokens
    const std::vector<int32_t> input_ids = {42, 105, 12, 88};

    // 1. Reference: Full forward pass on all 4 tokens at once (no cache)
    bmgpt::Tensor full_logits = model.forward(input_ids);
    ASSERT_EQ(full_logits.ndim(), 2u);
    ASSERT_EQ(full_logits.size(0), 4u);
    const size_t vocab_size = full_logits.size(1);

    // 2. Incremental forward pass: 1 token at a time with KV-Cache
    bmgpt::KVCache cache(model.n_layers());

    float max_diff = 0.0f;
    for (size_t t = 0; t < input_ids.size(); ++t) {
        bmgpt::Tensor step_logits = model.forward({input_ids[t]}, &cache);
        ASSERT_EQ(step_logits.ndim(), 2u);
        ASSERT_EQ(step_logits.size(0), 1u);
        ASSERT_EQ(step_logits.size(1), vocab_size);

        // Compare step_logits[0, :] with full_logits[t, :]
        const float* full_row = full_logits.data() + t * vocab_size;
        const float* step_row = step_logits.data();

        for (size_t v = 0; v < vocab_size; ++v) {
            float diff = std::abs(step_row[v] - full_row[v]);
            if (diff > max_diff) {
                max_diff = diff;
            }
            EXPECT_NEAR(step_row[v], full_row[v], 1e-5f)
                << "Mismatch at token position " << t << ", vocab index " << v;
        }
    }

    EXPECT_LT(max_diff, 1e-5f) << "Max discrepancy between cached and uncached forward pass exceeded 1e-5";
}

TEST(KVCacheNumerical, PrefillPlusDecodeMatchesFullForward) {
    bmgpt::WeightLoader loader(kMicroWeights);
    bmgpt::Model        model(loader, micro_config());

    const std::vector<int32_t> full_ids = {42, 105, 12, 88};
    bmgpt::Tensor ref_logits = model.forward(full_ids);
    const size_t vocab_size = ref_logits.size(1);

    // Prefill with first 2 tokens, then decode tokens 2 and 3 one by one
    bmgpt::KVCache cache(model.n_layers());

    // Prefill {42, 105}
    bmgpt::Tensor prefill_logits = model.forward({42, 105}, &cache);
    EXPECT_EQ(cache.seq_len(), 2u);

    // Check prefill outputs against ref rows 0 and 1
    for (size_t t = 0; t < 2; ++t) {
        const float* ref_row = ref_logits.data() + t * vocab_size;
        const float* cur_row = prefill_logits.data() + t * vocab_size;
        for (size_t v = 0; v < vocab_size; ++v) {
            EXPECT_NEAR(cur_row[v], ref_row[v], 1e-5f);
        }
    }

    // Decode token 12
    bmgpt::Tensor dec1 = model.forward({12}, &cache);
    EXPECT_EQ(cache.seq_len(), 3u);
    for (size_t v = 0; v < vocab_size; ++v) {
        EXPECT_NEAR(dec1.data()[v], ref_logits.data()[2 * vocab_size + v], 1e-5f);
    }

    // Decode token 88
    bmgpt::Tensor dec2 = model.forward({88}, &cache);
    EXPECT_EQ(cache.seq_len(), 4u);
    for (size_t v = 0; v < vocab_size; ++v) {
        EXPECT_NEAR(dec2.data()[v], ref_logits.data()[3 * vocab_size + v], 1e-5f);
    }
}

// ── Autoregressive Greedy Generation Determinism Test ────────────────────────

TEST(KVCacheNumerical, AutoregressiveGenerationIdentical) {
    bmgpt::WeightLoader loader(kMicroWeights);
    bmgpt::Model        model(loader, micro_config());

    const std::vector<int32_t> prompt = {42, 105};
    const size_t kGenerateTokens = 8;

    // 1. Generate without cache (re-forwarding the whole sequence every step)
    std::vector<int32_t> seq_no_cache = prompt;
    for (size_t step = 0; step < kGenerateTokens; ++step) {
        bmgpt::Tensor logits = model.forward(seq_no_cache);
        // Argmax on last token
        const size_t T = logits.size(0);
        const size_t V = logits.size(1);
        const float* last_row = logits.data() + (T - 1) * V;
        int32_t next_tok = static_cast<int32_t>(
            std::distance(last_row, std::max_element(last_row, last_row + V)));
        seq_no_cache.push_back(next_tok);
    }

    // 2. Generate with KV-Cache (prefill prompt once, then 1 token at a time)
    std::vector<int32_t> seq_with_cache = prompt;
    bmgpt::KVCache cache(model.n_layers());

    // Prefill
    bmgpt::Tensor prefill_logits = model.forward(prompt, &cache);
    const size_t V = prefill_logits.size(1);
    const float* prefill_last = prefill_logits.data() + (prompt.size() - 1) * V;
    int32_t first_generated = static_cast<int32_t>(
        std::distance(prefill_last, std::max_element(prefill_last, prefill_last + V)));
    seq_with_cache.push_back(first_generated);

    // Decode remaining tokens
    int32_t current_token = first_generated;
    for (size_t step = 1; step < kGenerateTokens; ++step) {
        bmgpt::Tensor step_logits = model.forward({current_token}, &cache);
        const float* step_row = step_logits.data();
        current_token = static_cast<int32_t>(
            std::distance(step_row, std::max_element(step_row, step_row + V)));
        seq_with_cache.push_back(current_token);
    }

    // The generated token sequences must match exactly
    EXPECT_EQ(seq_with_cache, seq_no_cache);
}
