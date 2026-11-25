/// @file test_sampler.cpp
/// @brief Unit tests for bmgpt::Sampler (Phase 5 — Tâche 2).

#include "baremetalgpt/Sampler.hpp"
#include "baremetalgpt/Tensor.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <vector>

// ── Argmax & Greedy Tests ────────────────────────────────────────────────────

TEST(SamplerTest, Argmax1D) {
    bmgpt::Tensor t({5}, {1.0f, 5.0f, 3.0f, 9.5f, 2.0f});
    EXPECT_EQ(bmgpt::Sampler::argmax(t), 3);
}

TEST(SamplerTest, Argmax2DLastRow) {
    // 2 rows of 4 elements. Row 0 max is at index 1, row 1 max is at index 2.
    bmgpt::Tensor t({2, 4}, {
        1.0f, 10.0f, 2.0f, 3.0f,
        0.5f,  2.0f, 8.5f, 1.0f
    });
    // Sampler on 2D tensor targets row T-1 (last row)
    EXPECT_EQ(bmgpt::Sampler::argmax(t), 2);
}

TEST(SamplerTest, GreedyConfigUsesArgmax) {
    bmgpt::Sampler sampler(12345);
    bmgpt::Tensor t({4}, {10.0f, 50.0f, 20.0f, 5.0f});

    bmgpt::SamplingConfig cfg = bmgpt::SamplingConfig::greedy();
    EXPECT_EQ(sampler.sample(t, cfg), 1);

    // Temperature <= 0 also triggers greedy
    cfg.temperature = 0.0f;
    EXPECT_EQ(sampler.sample(t, cfg), 1);

    // top_k == 1 also triggers greedy
    cfg.temperature = 1.0f;
    cfg.top_k = 1;
    EXPECT_EQ(sampler.sample(t, cfg), 1);
}

TEST(SamplerTest, InvalidTensorShapesThrow) {
    bmgpt::Sampler sampler(42);
    bmgpt::SamplingConfig cfg = bmgpt::SamplingConfig::greedy();

    // 0-D tensor
    bmgpt::Tensor empty_tensor;
    EXPECT_THROW(sampler.sample(empty_tensor, cfg), std::invalid_argument);
    EXPECT_THROW(bmgpt::Sampler::argmax(empty_tensor), std::invalid_argument);

    // 3-D tensor
    bmgpt::Tensor t3d({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    EXPECT_THROW(sampler.sample(t3d, cfg), std::invalid_argument);
    EXPECT_THROW(bmgpt::Sampler::argmax(t3d), std::invalid_argument);
}

// ── Reproducibility with Seed ────────────────────────────────────────────────

TEST(SamplerTest, ReproducibleSamplingWithSeed) {
    bmgpt::SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k       = 0;
    cfg.top_p       = 1.0f;
    cfg.seed        = 42;

    bmgpt::Tensor logits({5}, {2.0f, 2.1f, 1.9f, 2.05f, 2.0f});

    bmgpt::Sampler sampler1(42);
    std::vector<int32_t> run1;
    for (int i = 0; i < 20; ++i) {
        run1.push_back(sampler1.sample(logits, cfg));
    }

    bmgpt::Sampler sampler2(42);
    std::vector<int32_t> run2;
    for (int i = 0; i < 20; ++i) {
        run2.push_back(sampler2.sample(logits, cfg));
    }

    EXPECT_EQ(run1, run2);
}

TEST(SamplerTest, SetSeedResetsSequence) {
    bmgpt::SamplingConfig cfg;
    cfg.temperature = 1.0f;
    bmgpt::Tensor logits({4}, {1.0f, 2.0f, 3.0f, 4.0f});

    bmgpt::Sampler sampler(100);
    std::vector<int32_t> seq1;
    for (int i = 0; i < 15; ++i) {
        seq1.push_back(sampler.sample(logits, cfg));
    }

    sampler.set_seed(100);
    std::vector<int32_t> seq2;
    for (int i = 0; i < 15; ++i) {
        seq2.push_back(sampler.sample(logits, cfg));
    }

    EXPECT_EQ(seq1, seq2);
}

// ── Top-K Filtering Tests ────────────────────────────────────────────────────

TEST(SamplerTest, TopKStrictConstraint) {
    bmgpt::Sampler sampler(777);

    // 6 tokens: indices 2, 4, 5 have the highest logits
    bmgpt::Tensor logits({6}, {1.0f, 2.0f, 10.0f, 3.0f, 9.0f, 8.0f});

    bmgpt::SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k       = 3; // Only indices 2 (10.0), 4 (9.0), 5 (8.0) can be chosen
    cfg.top_p       = 1.0f;

    for (int i = 0; i < 100; ++i) {
        int32_t tok = sampler.sample(logits, cfg);
        EXPECT_TRUE(tok == 2 || tok == 4 || tok == 5)
            << "Top-K violated: token " << tok << " selected while top-3 are {2, 4, 5}";
    }
}

// ── Top-P (Nucleus) Filtering Tests ──────────────────────────────────────────

TEST(SamplerTest, TopPStrictConstraint) {
    bmgpt::Sampler sampler(999);

    // Token 0 has dominant logit (prob > 0.95)
    // Token 1 has moderate logit
    // Tokens 2, 3 have very small logits
    bmgpt::Tensor logits({4}, {10.0f, 5.0f, 0.0f, 0.0f});

    bmgpt::SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k       = 0;
    cfg.top_p       = 0.90f; // Only token 0 is needed to exceed 0.90 prob

    for (int i = 0; i < 50; ++i) {
        int32_t tok = sampler.sample(logits, cfg);
        EXPECT_EQ(tok, 0) << "Top-P violated: token " << tok << " selected while token 0 has > 90% probability";
    }
}

// ── Temperature Scaling Distribution ─────────────────────────────────────────

TEST(SamplerTest, LowTemperatureConcentratesOnArgmax) {
    bmgpt::Sampler sampler(42);
    // Token 1 has logit 3.0, others have 2.0
    bmgpt::Tensor logits({3}, {2.0f, 3.0f, 2.0f});

    bmgpt::SamplingConfig cfg;
    cfg.temperature = 0.05f; // Extremely low temperature -> sharp probability spike on index 1

    int count_argmax = 0;
    const int kTrials = 100;
    for (int i = 0; i < kTrials; ++i) {
        if (sampler.sample(logits, cfg) == 1) {
            count_argmax++;
        }
    }
    // With T = 0.05, exp((3-2)/0.05) = exp(20) > 4.8e8 -> 99.9999% prob
    EXPECT_EQ(count_argmax, kTrials);
}

TEST(SamplerTest, HighTemperatureFlattensDistribution) {
    bmgpt::Sampler sampler(1337);
    bmgpt::Tensor logits({3}, {5.0f, 2.0f, 1.0f});

    bmgpt::SamplingConfig cfg;
    cfg.temperature = 100.0f; // Very high temperature -> close to uniform ~33% each

    std::map<int32_t, int> counts;
    const int kTrials = 3000;
    for (int i = 0; i < kTrials; ++i) {
        counts[sampler.sample(logits, cfg)]++;
    }

    // Each of the 3 tokens should be chosen between 20% and 45% of the time
    for (int i = 0; i < 3; ++i) {
        EXPECT_GT(counts[i], 600) << "Token " << i << " selected too rarely: " << counts[i];
        EXPECT_LT(counts[i], 1600) << "Token " << i << " selected too often: " << counts[i];
    }
}
