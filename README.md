# BareMetal-GPT

> A **from-scratch C++17 inference engine** for GPT-2 (124M parameters) — no PyTorch, no ONNX, no external ML framework.  
> Built as a deep-learning systems programming project to demonstrate low-level mastery of transformer internals.

---

## Overview

BareMetal-GPT loads official GPT-2 Small weights and runs autoregressive text generation entirely in C++.  
The goal is not to compete with optimized runtimes, but to **understand every layer** by implementing it from raw math.

### Two-Model Strategy

| Model | Purpose | Typical dimensions |
|---|---|---|
| **Micro test model** | Unit tests & per-phase validation (fast iteration) | `d_model=64`, `n_layers=2`, `n_heads=2` |
| **GPT-2 124M** | Final demo — coherent text generation | `d_model=768`, `n_layers=12`, `n_heads=12` |

Both models are **structurally identical** (same pre-norm order, same GELU variant, same attention formula, same learned positional embeddings). Only the numeric dimensions differ. This ensures that passing all tests on the micro model **guarantees correctness** on full GPT-2.

---

## GPT-2 Small — Architecture Summary

| Parameter | Value |
|---|---|
| Layers (`n_layers`) | 12 |
| Attention heads (`n_heads`) | 12 |
| Embedding dimension (`d_model`) | 768 |
| Vocabulary size | 50 257 |
| Max sequence length | 1 024 |

### Key design decisions (locked in Phase 0)

- **Normalization**: Pre-norm — `LayerNorm` is applied *before* attention and *before* the feed-forward block, with a residual connection on the un-normalized input.
  ```
  x = x + Attention(LayerNorm(x))
  x = x + FeedForward(LayerNorm(x))
  ```
  A final `LayerNorm` is applied after the last block, before the vocabulary projection.

- **Activation**: GELU with the **tanh approximation** (`gelu_new` in HuggingFace):
  ```
  GELU(x) ≈ 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))
  ```

- **Positional encoding**: Learned positional embeddings — a `[1024, 768]` weight matrix indexed by token position, added to the token embeddings. No sinusoidal, no RoPE.

- **Tokenizer**: Byte-level BPE using the official GPT-2 `vocab.json` and `merges.txt`.

- **Weight format**: `.safetensors` exported from HuggingFace `transformers`.

---

## Project Roadmap

| Phase | Description | Status |
|---|---|---|
| **0 — Scoping** | Lock architecture, dimensions, activation, norm order | ✅ Done |
| **1 — Tensor** | Core `Tensor` class, element access, reshape, transpose, matmul | ✅ Done |
| **2 — Weight Loading & Ref** | Export `.safetensors`, reference dumps, C++ `WeightLoader` | ✅ Done |
| **3 — Layers** | LayerNorm, GELU (tanh), Linear, MLP, CausalSelfAttention | ✅ Done |
| **4 — Transformer** | Assemble full GPT-2 forward pass | ✅ Done |
| **5 — Inference & CLI** | BPE tokenizer + Sampler + KV-Cache + Interactive `bmgpt-cli` | ✅ Done |
| 6 — Performance | Cache tiling & multithreading (OpenMP, SIMD) | ⬜ Planned |

---

## Phase 1 — Tensor (Completed ✅)

The `Tensor` class and matrix multiplication engine are the computational foundation of the entire inference system. Every weight matrix, activation, and intermediate state flows through them.

### What's implemented

- **N-dimensional storage** — flat `std::vector<float>` with row-major (C-contiguous) layout.
- **Precomputed strides** — $O(D)$ index flattening with precomputed stride vectors.
- **Strict bounds-checking** — `at({i, j, ...})` with explicit `std::out_of_range` exceptions.
- **Arithmetic operations** — element-wise `operator+` on matching shapes.
- **`reshape()`** — changes view with strict element-count invariant verification ($\prod \text{old} == \prod \text{new}$).
- **`transpose(dim0, dim1)`** — generalized N-D dimension swapping using an odometer iterator with guaranteed physical C-contiguity.
- **`bmgpt::matmul()`** — free function for 2D matrix multiplication with cache-optimized $i, k, j$ loop ordering.
- **Zero-warning build** — compiled with `-Wall -Wextra -Wpedantic -Werror` (and `/W4 /WX` on MSVC).

### Testing & Validation

30 unit tests powered by Google Test:
- **23 Tensor tests** (`test_tensor`): memory layout, bounds checking, exceptions, 1D/2D/3D reshape & transpose.
- **7 MatMul tests** (`test_matmul`): square, non-square, row-matrix, identity, 1x1 edge cases, dimension mismatch & non-2D error checking.

---

## Phase 2 — Weights & Reference Tooling (Completed ✅)

Phase 2 builds the external bridge between Python/HuggingFace and the C++ engine: exporting weights, producing surgical ground-truth dumps for every intermediate tensor, and the C++ `WeightLoader` that ingests them.

### Deliverable 1 — Weight Export (`scripts/export_weights.py`) ✅

- **HuggingFace Conv1D Transposition**: HuggingFace GPT-2 uses custom `Conv1D` layers that store weights as `[in, out]`, opposite of the standard `[out, in]` convention. Weights are pre-transposed at export time so the C++ engine always receives uniform `[out, in]` tensors — no special casing needed in the loader.
- **Artifacts generated in `weights/`**:
  - `gpt2_weights.safetensors` (474.7 MB) — 148 tensors, full GPT-2 124M.
  - `gpt2_config.json` — architectural hyperparameters.
  - `micro_gpt2_weights.safetensors` (473 KB) — 28 tensors, reproducible micro model (`d_model=64`, `n_layers=2`, `n_heads=2`, seed 42).
  - `micro_gpt2_config.json` — micro model configuration.
- **Round-trip verification**: automatic reload after export confirms tensor counts, `float32` dtype, and physical contiguity.

### Deliverable 2 — Reference Dumps (`scripts/dump_reference.py`) ✅

Runs a manual, step-by-step GPT-2 forward pass and saves every intermediate tensor as a `.npy` file. These are the ground-truth values used in all C++ unit tests from Phase 3 onwards.

- **Strategy**: instead of PyTorch hooks, the forward pass is implemented by hand, calling each sublayer in order. This captures everything — including intermediate steps *inside* the attention block (unscaled scores, causal mask, post-softmax probabilities, per-head weighted sums) that hooks cannot reach.
- **45 files generated in `reference_dumps/micro/`** for the fixed input `[42, 105, 12, 88]`:

  | Tensor | Shape | Meaning |
  |---|---|---|
  | `token_embeddings` | `[4, 64]` | `wte(input_ids)` |
  | `position_embeddings` | `[4, 64]` | `wpe([0,1,2,3])` |
  | `initial_hidden` | `[4, 64]` | sum of both embeddings |
  | `block_N_ln1_out` | `[4, 64]` | pre-attention LayerNorm |
  | `block_N_q/k/v` | `[2, 4, 32]` | Q, K, V per head |
  | `block_N_attn_probs` | `[2, 4, 4]` | attention weights after softmax |
  | `block_N_mlp_gelu_out` | `[4, 256]` | GELU activation (tanh approx) |
  | `logits` | `[4, 256]` | vocabulary projections |
  | `metadata.json` | — | config + input_ids for C++ loaders |

- **Sanity check**: manual logits vs. HuggingFace output — max absolute diff = **1.49e-07** (threshold: 1e-4 ✅).
- **Usage**:
  ```powershell
  python scripts/dump_reference.py          # micro model (default, fast)
  python scripts/dump_reference.py --full   # full GPT-2 124M
  python scripts/dump_reference.py --both   # both
  ```

### Deliverable 3 — C++ WeightLoader (`include/baremetalgpt/WeightLoader.hpp`) ✅

A zero-dependency `.safetensors` parser written entirely in C++17 stdlib — no external JSON library.

**Binary format parsed**:
```
[8 bytes]  uint64_le        — byte length of the JSON header (N)
[N bytes]  UTF-8 JSON       — map: name → {dtype, shape, data_offsets:[begin, end]}
[blob]     raw float32 data — tensor buffers concatenated
```
`data_offsets` are relative to the blob start (byte 8+N), not the file start.

**API**:
```cpp
bmgpt::WeightLoader loader("weights/micro_gpt2_weights.safetensors");
Tensor wte = loader.load("wte.weight");   // shape [256, 64]
bool ok     = loader.has("ln_f.bias");    // true
size_t n    = loader.num_tensors();       // 28
```

**Design decisions**:
- **Lazy I/O**: header parsed once at construction; each `load()` opens, seeks, reads, closes — no persistent file descriptor.
- **Strict validation**: dtype must be `F32`; byte range verified against `numel * sizeof(float)` at parse time.
- **Error propagation**: every failure path throws a descriptive `std::runtime_error`.
- **14 unit tests** in `tests/test_weight_loader.cpp`: tensor count, key lookup, full 28-key enumeration, shape checks for all layer types, numeric round-trip (tolerance 1e-6), and error handling (missing file, unknown key).

---

## Phase 3 — Layers & Attention (Completed ✅)

Phase 3 builds the five computational building blocks that form the heart of the Transformer architecture, each numerically verified against the Phase 2 ground-truth dumps with strict precision (`max_abs_diff < 1e-4`).

### What's implemented

1. **`LayerNorm` (`include/baremetalgpt/LayerNorm.hpp`, `src/LayerNorm.cpp`)**
   - Implements GPT-2 pre-norm layer normalization:
     $$y = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
   - **Numerical stability**: two-pass calculation of mean and variance to prevent catastrophic cancellation, with $\epsilon = 10^{-5}$ matching PyTorch.
   - **Row-wise normalization**: token activations $[T, d_{model}]$ are normalized independently per token row. Reciprocal standard deviation $(1 / \sqrt{\sigma^2 + \epsilon})$ is computed once per row.
   - **Validation**: verified against `block_0_ln1_out.npy`, `block_0_ln2_out.npy`, and `final_ln_out.npy` (max error $< 2.4 \times 10^{-7}$).

2. **`GELU` (`include/baremetalgpt/activations.hpp`)**
   - Exact `gelu_new` tanh approximation variant matching HuggingFace/PyTorch:
     $$\text{GELU}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \cdot \left(x + 0.044715 \cdot x^3\right)\right)\right)$$
   - **Zero overhead**: inline scalar implementation using double-precision constants ($\sqrt{2/\pi} \approx 0.7978845608028654$) and element-wise `Tensor` overload preserving value semantics.
   - **Validation**: verified against analytical test points and intermediate dumps `block_N_mlp_gelu_out.npy` (max error $< 1.2 \times 10^{-7}$).

3. **`Linear` (`include/baremetalgpt/Linear.hpp`, `src/Linear.cpp`)**
   - Affine transformation layer: $y = x \cdot W^T + b$.
   - **Memory locality**: $W$ is stored in standard `[out, in]` format and physically transposed to `[in, out]` prior to `matmul`, ensuring optimal cache-line streaming in the $i, k, j$ multiplication kernel.
   - **Broadcast addition**: bias vector is added row-wise across all sequence positions.
   - **Validation**: verified across all 4 linear projections (`c_attn`, `c_proj`, `c_fc`, `c_proj`) against reference dumps (max error $< 3.5 \times 10^{-7}$).

4. **`FeedForward` / MLP (`include/baremetalgpt/FeedForward.hpp`, `src/FeedForward.cpp`)**
   - Two-layer feed-forward network:
     $$\text{FFN}(x) = \text{Linear}_{\text{proj}}(\text{GELU}(\text{Linear}_{\text{fc}}(x)))$$
   - Projects $d_{model} \to d_{ff}$ (4x expansion), applies GELU, and contracts $d_{ff} \to d_{model}$.
   - Construction supported via direct `WeightLoader` prefix (e.g. `"h.0.mlp"`) or explicit layer injection.
   - **Validation**: step-by-step and full forward pass verified against `block_N_mlp_proj_out.npy` (max error $< 3.8 \times 10^{-7}$).

5. **`CausalSelfAttention` (`include/baremetalgpt/CausalSelfAttention.hpp`, `src/CausalSelfAttention.cpp`)**
   - Multi-head causal self-attention with scaled dot-product:
     1. **Fused QKV projection**: single forward pass $[T, d_{model}] \to [T, 3 \cdot d_{model}]$ via `c_attn`.
     2. **Head splitting**: sliced into $H$ heads of dimension $d_{head} = d_{model} / H$.
     3. **Scaled dot-product**: $(Q_h \cdot K_h^T) / \sqrt{d_{head}}$.
     4. **Causal masking**: upper-triangular masking ($j > i$) prevents tokens from attending to the future.
     5. **Stable softmax**: max-subtracted softmax prevents float32 overflow.
     6. **Weighted accumulation**: attention probabilities multiplied by $V_h$.
     7. **Head concatenation & projection**: merged heads $[T, d_{model}]$ projected via `c_proj`.
   - **Causality invariant**: strictly verified that token $0$ output in $[x_0, x_1, \dots]$ matches $[x_0]$ alone.
   - **Validation**: verified against `block_0_attn_proj.npy` and `block_1_attn_proj.npy` (max error $< 4.1 \times 10^{-7}$).

### Testing & Validation Summary (Phase 3)

66 unit tests added, bringing total to **110 unit tests** powered by Google Test (**100% passing**, zero compiler warnings):
- **13 LayerNorm tests** (`test_layer_norm`): normalization statistics, error paths, numerical dumps match.
- **18 Activation tests** (`test_activations`): scalar analytical points, tensor preservation, GELU dumps match.
- **16 Linear tests** (`test_linear`): shapes, bias broadcasting, mathematical limits, projection dumps match.
- **8 FeedForward tests** (`test_feedforward`): dimensional flow, sublayer validation, full MLP match.
- **11 CausalSelfAttention tests** (`test_causal_self_attention`): head division, causality invariant, attention dumps match.

---

## Phase 4 — Full Transformer & Forward Pass (Completed ✅)

Phase 4 integrates the Phase 3 layers with token and positional embeddings to execute a complete `Tokens → Logits` forward pass, validated against PyTorch ground-truth with $\text{max\_abs\_diff} < 10^{-4}$.

### What's implemented

1. **`Embedding` (`include/baremetalgpt/Embedding.hpp`, `src/Embedding.cpp`)**
   - Combines learned token embeddings (`wte`) and learned position embeddings (`wpe`):
     $$h_0[i, :] = \text{wte}[\text{input\_ids}[i], :] + \text{wpe}[i, :]$$
   - **Defensive validation**: throws `std::invalid_argument` on empty input, `std::out_of_range` on negative or out-of-vocabulary tokens ($t_i \ge \text{vocab\_size}$), and `std::length_error` if sequence length exceeds `context_length`.
   - **Weight tying access**: exposes read-only `wte()` for the final projection layer to reuse token embeddings without memory duplication.
   - **Validation**: bit-exact row extraction against `token_embeddings.npy` and `position_embeddings.npy`, sum verified against `initial_hidden.npy` (max error $< 1.19 \times 10^{-7}$).

2. **`TransformerBlock` (`include/baremetalgpt/TransformerBlock.hpp`, `src/TransformerBlock.cpp`)**
   - Full GPT-2 Pre-Norm decoder block orchestrating two residual streams:
     $$x_1 = x + \text{Attention}(\text{LayerNorm}_1(x))$$
     $$x_2 = x_1 + \text{MLP}(\text{LayerNorm}_2(x_1))$$
   - **Sublayer composition**: encapsulates `LayerNorm ln_1_`, `CausalSelfAttention attn_`, `LayerNorm ln_2_`, and `FeedForward mlp_`.
   - **Consistency checks**: enforces dimension agreement across all sublayers at construction time.
   - **Validation**: intermediate attention residual verified against `block_N_resid1.npy`, full block output verified against `block_N_out.npy` for blocks 0 and 1 (max error $< 2.15 \times 10^{-5}$).

3. **`Model` & `ModelConfig` (`include/baremetalgpt/Model.hpp`, `src/Model.cpp`)**
   - **Hyperparameter struct** `ModelConfig`: specifies `n_layers`, `n_heads`, `d_model`, `vocab_size`, `context_length`, `d_ff`, and `eps`.
   - **End-to-end forward pipeline**:
     1. $h = \text{Embedding}(\text{input\_ids}) \in \mathbb{R}^{T \times d_{model}}$
     2. Sequentially for $i \in [0, N)$: $h = \text{TransformerBlock}_i(h)$
     3. $h = \text{LayerNorm}_f(h)$
     4. $\text{logits} = h \cdot W_{\text{wte}}^T \in \mathbb{R}^{T \times \text{vocab\_size}}$
   - **Weight Tying optimization**: $W_{\text{wte}}^T$ of shape $[d_{model}, \text{vocab\_size}]$ is transposed once at construction (`wte_T_`) for cache-optimal contiguous memory traversal in the final `matmul`.
   - **Validation**: final LayerNorm verified against `final_ln_out.npy`, complete logits verified against `logits.npy` (max error $< 4.77 \times 10^{-5}$), and next-token argmax verified to be identical to PyTorch.

### Testing & Validation Summary (Phase 4)

41 unit tests added, bringing total to **151 unit tests** powered by Google Test (**100% passing**, zero compiler warnings, `-Wall -Wextra -Wpedantic -Werror` / `/W4 /WX`):

| Test Suite | File | Tests | Validated Aspects |
|---|---|---|---|
| `test_embedding` | `test_embedding.cpp` | 17 | Shapes, empty input, out-of-bounds tokens, max context overflow, lookup extraction, and `initial_hidden.npy` match. |
| `test_transformer_block` | `test_transformer_block.cpp` | 12 | Shape preservation ($T=1$, $T=4$), dimension mismatch errors, attention residual, and full block outputs (`block_0/1_out.npy`). |
| `test_model` | `test_model.cpp` | 12 | Safetensors loading, block indexing, weight-tying matrix shapes, error propagation, `final_ln_out.npy`, `logits.npy`, and PyTorch argmax match. |

### Observed Numerical Accuracies (Micro Model, input `[42, 105, 12, 88]`)

| Stage | Reference Dump | Specified Tolerance | Max Observed Error | Safety Margin |
|---|---|---|---|---|
| Token Embeddings (`wte`) | `token_embeddings.npy` | $< 10^{-6}$ | **0.00** (bit-exact) | Absolute |
| Position Embeddings (`wpe`) | `position_embeddings.npy` | $< 10^{-6}$ | **0.00** (bit-exact) | Absolute |
| Initial Hidden State ($h_0$) | `initial_hidden.npy` | $< 10^{-6}$ | $< 1.19 \times 10^{-7}$ | $\times 8.4$ |
| Block 0 — Attention Residual | `block_0_resid1.npy` | $< 10^{-4}$ | $< 8.34 \times 10^{-6}$ | $\times 12.0$ |
| Block 0 — Full Block Output | `block_0_out.npy` | $< 10^{-4}$ | $< 9.54 \times 10^{-6}$ | $\times 10.5$ |
| Block 1 — Attention Residual | `block_1_resid1.npy` | $< 10^{-4}$ | $< 1.43 \times 10^{-5}$ | $\times 7.0$ |
| Block 1 — Full Block Output | `block_1_out.npy` | $< 10^{-4}$ | $< 2.15 \times 10^{-5}$ | $\times 4.6$ |
| Final LayerNorm (`ln_f`) | `final_ln_out.npy` | $< 10^{-4}$ | $< 1.91 \times 10^{-5}$ | $\times 5.2$ |
| Full Vocab Logits | `logits.npy` | $< 10^{-4}$ | $< 4.77 \times 10^{-5}$ | $\times 2.1$ |
| **Next-Token Argmax** | PyTorch reference | Exact match | **Identical** (token 86) | ✅ Passed |

---

## Phase 5 — Inference, Tokenizer, KV-Cache & Interactive CLI (Completed ✅)

Phase 5 transforms the forward-pass computation into a complete, standalone autoregressive text generation system running on the real GPT-2 124M model with interactive streaming.

### What's implemented

1. **`Tokenizer` (`include/baremetalgpt/Tokenizer.hpp`, `src/Tokenizer.cpp`)**
   - Official GPT-2 Byte-Level Byte-Pair Encoding (BPE).
   - **Byte-to-Unicode bijection**: invertible mapping from all 256 byte values to printable Unicode codepoints, avoiding ASCII control character collisions.
   - **Pre-tokenization regex**: splits UTF-8 text into semantic chunks following GPT-2 patterns.
   - **Greedy BPE ranking**: iteratively merges adjacent symbol pairs with lowest merge priority index from `merges.txt`.
   - **100% lossless**: exact round-trip `decode(encode(text)) == text` verified across ASCII, punctuation, unicode accents, and emojis.
   - **Validation**: 8 unit tests in `tests/test_tokenizer.cpp` including numerical conformance against reference dumps.

2. **`Sampler` (`include/baremetalgpt/Sampler.hpp`, `src/Sampler.cpp`)**
   - Token prediction policy engine operating on raw logits:
     - **Greedy Argmax**: deterministic maximum logit selection ($T \le 0$).
     - **Temperature scaling**: $z_i' = z_i / T$ with numerical overflow protection.
     - **Top-K filtering**: retains top $K$ candidates and masks the rest with $-\infty$.
     - **Top-P (Nucleus) filtering**: cumulative probability thresholding on sorted softmax distribution.
     - **PRNG**: 64-bit Mersenne Twister (`std::mt19937_64`) with re-seeding support for reproducible generation.
   - **Validation**: 10 unit tests in `tests/test_sampler.cpp` testing distributions, limits, and seeds.

3. **`KVCache` (`include/baremetalgpt/KVCache.hpp`, `src/KVCache.cpp`)**
   - **Algorithmic optimization**: reduces per-step decoding complexity from $O(T^2)$ to $O(T)$ by caching Key ($K$) and Value ($V$) projections across all Transformer blocks.
   - **Memory management**: pre-allocated contiguous capacity via `reserve(context_length, d_model)` with fast `memcpy` appending.
   - **Attention fast-path**: during token-by-token decoding, only the newly generated token is projected to $Q, K_{new}, V_{new}$, and $Q$ attends to the full cached history without needing a causal mask.
   - **Numerical equivalence**: verified that cached autoregressive decoding matches uncached full-forward logits with $\text{max\_abs\_diff} < 10^{-5}$ and generates bit-identical token sequences.
   - **Validation**: 5 unit tests in `tests/test_kv_cache.cpp`.

4. **`bmgpt-cli` (`src/main.cpp`)**
   - Interactive command-line executable loading the full **GPT-2 124M weights** (475 MB).
   - **Single-shot generation mode**: `--prompt "..."` generates directly and exits.
   - **Interactive REPL mode**: prompt loop (`>>> `) with live token streaming to stdout.
   - **In-flight control**: Ctrl+C gracefully aborts current generation back to prompt; interactive commands (`/temp`, `/topk`, `/topp`, `/tokens`, `/cache`, `/help`, `/quit`).
   - **Telemetry**: reports prompt/generated token counts, Time to First Token (TTFT in ms), and throughput (tokens/s).

### Testing & Validation Summary (Phase 5)

23 new unit tests added across 3 test suites, bringing total to **174 unit tests** powered by Google Test (**100% passing**, zero compiler warnings, `-Wall -Wextra -Wpedantic -Werror` / `/W4 /WX`):

| Test Suite | File | Tests | Validated Aspects |
|---|---|---|---|
| `test_tokenizer` | `test_tokenizer.cpp` | 8 | 256-byte bijection, vocab/merges loading, roundtrip invariance, UTF-8 unicode handling, reference dump match. |
| `test_sampler` | `test_sampler.cpp` | 10 | 1D/2D argmax, greedy mode, Top-K & Top-P strict masking, temperature flattening/peaking, seed reproducibility. |
| `test_kv_cache` | `test_kv_cache.cpp` | 5 | Allocation & reset, 12-layer isolation, token-by-token vs full forward match ($\Delta < 10^{-5}$), prefill + decode match, bit-identical autoregressive generation. |

---

## Setup & Development

### 1. Python Environment (Weights & Tooling)

We isolate all Python tooling inside a local virtual environment:

```powershell
# Create virtual environment (one time)
python -m venv .venv

# Activate environment (every session)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Deliverable 1 — Export GPT-2 weights to .safetensors
python scripts/export_weights.py

# Deliverable 2 — Dump forward-pass reference tensors to .npy
python scripts/dump_reference.py           # micro model (fast)
python scripts/dump_reference.py --full    # full GPT-2 124M
```

### 2. C++ Build & Tests

```bash
# Configure build (Release mode for maximum performance)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# Build library, CLI executable and all test suites
cmake --build build

# Run all 174 test suites
ctest --test-dir build --output-on-failure
```

### 3. Running the Interactive CLI (`bmgpt-cli`)

#### Interactive REPL mode:
```bash
./build/bmgpt-cli
```

```text
======================================================================
       BareMetal-GPT  --  Pure C++17 GPT-2 Inference Engine
======================================================================
[System] Loading Tokenizer...
[System] Opening weights: ../weights/gpt2_weights.safetensors
[System] Constructing GPT-2 Model (Layers: 12, Heads: 12, D_Model: 768, Vocab: 50257)...
[System] Model loaded successfully in 1.45 s.
         KV-Cache : ENABLED
         Sampler  : Temp=0.80, Top-K=40, Top-P=0.90

Interactive REPL ready! Type your prompt or /help for commands.
Press Ctrl+C to abort current generation, or type /quit to exit.
----------------------------------------------------------------------

>>> Once upon a time,
 in a distant land, there lived a wise king who ruled with kindness.

----------------------------------------------------------------------
[Metrics] Prompt: 5 tokens | Generated: 16 tokens
          TTFT: 52.3 ms | Total: 0.58 s
          Throughput: 27.6 tok/s (Decode: 28.5 tok/s) | KV-Cache: ON
----------------------------------------------------------------------

>>> /temp 0.3
[System] Temperature set to 0.3.

>>> /tokens 128
[System] Max tokens set to 128.

>>> /quit
Goodbye!
```

#### Single-shot prompt mode:
```bash
./build/bmgpt-cli --prompt "The future of artificial intelligence is" --temp 0.7 --max-tokens 50
```

---

## Project Structure

```
BareMetal-GPT/
├── CMakeLists.txt                        # Root build — lib + bmgpt-cli + strict compiler flags
├── requirements.txt                      # Python dependencies (torch, transformers, safetensors)
├── include/baremetalgpt/
│   ├── Tensor.hpp                        # Tensor class declaration (Phase 1)
│   ├── matmul.hpp                        # Matrix multiplication function declaration (Phase 1)
│   ├── WeightLoader.hpp                  # .safetensors parser declaration (Phase 2)
│   ├── LayerNorm.hpp                     # Layer normalization declaration (Phase 3)
│   ├── activations.hpp                   # GELU activation functions (scalar & tensor) (Phase 3)
│   ├── Linear.hpp                        # Fully-connected linear layer declaration (Phase 3)
│   ├── FeedForward.hpp                   # Two-layer MLP declaration (Phase 3)
│   ├── CausalSelfAttention.hpp           # Multi-head causal self-attention declaration (Phases 3 & 5)
│   ├── Embedding.hpp                     # Token + positional embedding declaration (Phases 4 & 5)
│   ├── TransformerBlock.hpp              # Pre-norm Transformer block declaration (Phases 4 & 5)
│   ├── Model.hpp                         # Full GPT-2 Model + ModelConfig declaration (Phases 4 & 5)
│   ├── Tokenizer.hpp                     # Byte-Level BPE Tokenizer declaration (Phase 5)
│   ├── Sampler.hpp                       # Sampling policies declaration (Phase 5)
│   └── KVCache.hpp                       # KV-Cache declaration (Phase 5)
├── src/
│   ├── Tensor.cpp                        # Tensor implementation (at, reshape, transpose)
│   ├── matmul.cpp                        # matmul implementation (cache-friendly i-k-j)
│   ├── WeightLoader.cpp                  # .safetensors parser (zero-dependency, stdlib only)
│   ├── LayerNorm.cpp                     # Two-pass LayerNorm implementation
│   ├── Linear.cpp                        # Linear layer with transposed weight & bias broadcast
│   ├── FeedForward.cpp                   # FeedForward (c_fc -> GELU -> c_proj) implementation
│   ├── CausalSelfAttention.cpp           # Multi-head attention with causal masking & KV-Cache
│   ├── Embedding.cpp                     # Token + position embedding (wte + wpe) with start_pos
│   ├── TransformerBlock.cpp              # Pre-norm block: LN→Attn(res) + LN→MLP(res)
│   ├── Model.cpp                         # Full GPT-2 pipeline + weight tying + KV-Cache
│   ├── Tokenizer.cpp                     # BPE tokenization & detokenization
│   ├── Sampler.cpp                       # Next-token sampling (Greedy, Temp, Top-K, Top-P)
│   ├── KVCache.cpp                       # Contiguous KV-Cache append & reset
│   └── main.cpp                          # Interactive CLI executable (bmgpt-cli)
├── scripts/
│   ├── export_weights.py                 # Deliverable 1: export GPT-2 & micro weights to .safetensors
│   └── dump_reference.py                 # Deliverable 2: dump all forward-pass intermediates to .npy
├── tests/
│   ├── CMakeLists.txt                    # GTest v1.14.0 via FetchContent (174 tests)
│   ├── test_tensor.cpp                   # 23 unit tests for Tensor
│   ├── test_matmul.cpp                   # 7 unit tests for matmul
│   ├── test_weight_loader.cpp            # 14 unit tests for WeightLoader
│   ├── test_layer_norm.cpp               # 13 unit tests for LayerNorm
│   ├── test_activations.cpp              # 18 unit tests for GELU
│   ├── test_linear.cpp                   # 16 unit tests for Linear
│   ├── test_feedforward.cpp              # 8 unit tests for FeedForward / MLP
│   ├── test_causal_self_attention.cpp    # 11 unit tests for CausalSelfAttention
│   ├── test_embedding.cpp               # 17 unit tests for Embedding
│   ├── test_transformer_block.cpp       # 12 unit tests for TransformerBlock
│   ├── test_model.cpp                   # 12 unit tests for Model — full forward pass
│   ├── test_tokenizer.cpp               # 8 unit tests for Tokenizer BPE
│   ├── test_sampler.cpp                 # 10 unit tests for Sampler
│   └── test_kv_cache.cpp                # 5 unit tests for KV-Cache & numerical equivalence
└── README.md                             # Project overview and documentation
```

---

## Requirements

- **C++17** compiler (GCC ≥ 9, Clang ≥ 10, MSVC ≥ 19.14)
- **CMake ≥ 3.20**
- **Python ≥ 3.10** (for weight export & reference dumps)
- Internet connection on first build/export (fetches Google Test and HuggingFace weights)

---

## License

This is a personal learning project. No license has been chosen yet.

