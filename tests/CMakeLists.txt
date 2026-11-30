# ---------- Google Test via FetchContent ----------
include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)

# Empêche GTest d'installer ses propres targets dans notre install
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

# ---------- Test executable ----------
add_executable(test_tensor
    test_tensor.cpp
)

target_link_libraries(test_tensor
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_tensor)

# ---------- MatMul tests ----------
add_executable(test_matmul
    test_matmul.cpp
)

target_link_libraries(test_matmul
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

gtest_discover_tests(test_matmul)

# ---------- WeightLoader tests ----------
add_executable(test_weight_loader
    test_weight_loader.cpp
)

target_link_libraries(test_weight_loader
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

# Inject absolute paths at compile time so tests locate weight files
# regardless of the working directory used by ctest.
target_compile_definitions(test_weight_loader
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
)

gtest_discover_tests(test_weight_loader)

# ---------- LayerNorm tests ----------
add_executable(test_layer_norm
    test_layer_norm.cpp
)

target_link_libraries(test_layer_norm
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

# Inject absolute paths at compile time so tests locate weight + dump files
# regardless of the working directory used by ctest.
target_compile_definitions(test_layer_norm
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_layer_norm)

# ---------- Activations (GELU) tests ----------
add_executable(test_activations
    test_activations.cpp
)

target_link_libraries(test_activations
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_activations
    PRIVATE
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_activations)

# ---------- Linear tests ----------
add_executable(test_linear
    test_linear.cpp
)

target_link_libraries(test_linear
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_linear
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_linear)

# ---------- FeedForward (MLP) tests ----------
add_executable(test_feedforward
    test_feedforward.cpp
)

target_link_libraries(test_feedforward
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_feedforward
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_feedforward)

# ---------- CausalSelfAttention tests ----------
add_executable(test_causal_self_attention
    test_causal_self_attention.cpp
)

target_link_libraries(test_causal_self_attention
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_causal_self_attention
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_causal_self_attention)

# ---------- Embedding tests (Phase 4) ----------
add_executable(test_embedding
    test_embedding.cpp
)

target_link_libraries(test_embedding
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_embedding
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_embedding)

# ---------- TransformerBlock tests (Phase 4) ----------
add_executable(test_transformer_block
    test_transformer_block.cpp
)

target_link_libraries(test_transformer_block
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_transformer_block
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_transformer_block)

# ---------- Model tests (Phase 4) ----------
add_executable(test_model
    test_model.cpp
)

target_link_libraries(test_model
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_model
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_model)

# ---------- Tokenizer tests (Phase 5) ----------
add_executable(test_tokenizer
    test_tokenizer.cpp
)

target_link_libraries(test_tokenizer
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_tokenizer
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_tokenizer)

# ---------- Sampler tests (Phase 5) ----------
add_executable(test_sampler
    test_sampler.cpp
)

target_link_libraries(test_sampler
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

gtest_discover_tests(test_sampler)

# ---------- KV-Cache tests (Phase 5) ----------
add_executable(test_kv_cache
    test_kv_cache.cpp
)

target_link_libraries(test_kv_cache
    PRIVATE
        baremetalgpt
        GTest::gtest_main
)

target_compile_definitions(test_kv_cache
    PRIVATE
        WEIGHTS_DIR=${CMAKE_SOURCE_DIR}/weights
        DUMPS_DIR=${CMAKE_SOURCE_DIR}/reference_dumps/micro
)

gtest_discover_tests(test_kv_cache)
