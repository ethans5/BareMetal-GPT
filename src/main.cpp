/// @file main.cpp
/// @brief Interactive CLI and autoregressive text generation REPL for BareMetal-GPT.
///
/// Combines the full pure-C++ inference engine:
///   - WeightLoader: .safetensors weights loader
///   - Tokenizer: GPT-2 Byte-Level BPE tokenizer (vocab.json, merges.txt)
///   - Model: Transformer architecture (Embedding, N × TransformerBlock, LayerNorm, Tied Logits)
///   - KVCache: O(T) incremental key-value caching
///   - Sampler: Greedy, Temperature scaling, Top-K, Top-P (nucleus) sampling
///
/// Supports two operation modes:
///   1. Single-shot prompt mode: `--prompt "Your prompt"` generates text and exits.
///   2. Interactive REPL mode: prompt loop (`>>> `) with streaming output and performance stats.

#include "baremetalgpt/KVCache.hpp"
#include "baremetalgpt/Model.hpp"
#include "baremetalgpt/Sampler.hpp"
#include "baremetalgpt/Tokenizer.hpp"
#include "baremetalgpt/WeightLoader.hpp"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Global signal handling for graceful generation interruption (Ctrl+C)
// ---------------------------------------------------------------------------

static std::atomic<bool> g_interrupted{false};

extern "C" void handle_sigint(int /*sig*/) {
    g_interrupted.store(true);
}

// ---------------------------------------------------------------------------
// CLI Options & Performance Metrics
// ---------------------------------------------------------------------------

struct CliOptions {
    std::string prompt;
    std::string weights_path;
    std::string config_path;
    std::string vocab_path;
    std::string merges_path;

    size_t   max_tokens  = 64;
    float    temperature = 0.8f;
    size_t   top_k       = 40;
    float    top_p       = 0.9f;
    uint64_t seed        = 42;
    bool     use_cache   = true;
    bool     interactive = true;
    bool     micro_mode  = false;
};

struct GenerationStats {
    size_t prompt_tokens    = 0;
    size_t generated_tokens = 0;
    double ttft_ms          = 0.0;
    double decode_time_s    = 0.0;
    double total_time_s     = 0.0;
    double decode_tok_per_s = 0.0;
    double total_tok_per_s  = 0.0;
    bool   interrupted      = false;
};

// ---------------------------------------------------------------------------
// File path helpers
// ---------------------------------------------------------------------------

static bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.is_open();
}

static std::string resolve_first_existing(const std::vector<std::string>& candidates) {
    for (const auto& c : candidates) {
        if (file_exists(c)) {
            return c;
        }
    }
    return "";
}

// ---------------------------------------------------------------------------
// JSON configuration parser
// ---------------------------------------------------------------------------

static bool parse_json_config(const std::string& path, bmgpt::ModelConfig& cfg) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    auto read_uint = [&](const std::string& key, size_t def) -> size_t {
        size_t pos = s.find("\"" + key + "\"");
        if (pos == std::string::npos) return def;
        pos = s.find(':', pos);
        if (pos == std::string::npos) return def;
        ++pos;
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
        size_t end = pos;
        while (end < s.size() && (s[end] >= '0' && s[end] <= '9')) ++end;
        if (end > pos) {
            try {
                return std::stoul(s.substr(pos, end - pos));
            } catch (...) {
                return def;
            }
        }
        return def;
    };

    cfg.n_layers       = read_uint("n_layers", 12);
    cfg.n_heads        = read_uint("n_heads", 12);
    cfg.d_model        = read_uint("d_model", 768);
    cfg.vocab_size     = read_uint("vocab_size", 50257);
    cfg.context_length = read_uint("context_length", 1024);
    cfg.d_ff           = read_uint("d_ff", 3072);
    cfg.eps            = 1e-5f;
    return true;
}

// ---------------------------------------------------------------------------
// Help & Banner
// ---------------------------------------------------------------------------

static void print_banner() {
    std::cout << "======================================================================\n";
    std::cout << "       BareMetal-GPT  --  Pure C++17 GPT-2 Inference Engine\n";
    std::cout << "======================================================================\n";
}

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  -p, --prompt <text>      Prompt to generate from (non-interactive mode)\n";
    std::cout << "  -m, --max-tokens <int>   Maximum new tokens to generate (default: 64)\n";
    std::cout << "  -t, --temp <float>       Sampling temperature (default: 0.8, <=0 for greedy)\n";
    std::cout << "  -k, --top-k <int>        Top-K filtering limit (default: 40, 0 to disable)\n";
    std::cout << "      --top-p <float>      Top-P nucleus filtering (default: 0.9, 1.0 to disable)\n";
    std::cout << "      --seed <int>         PRNG seed for reproducibility (default: 42)\n";
    std::cout << "      --no-cache           Disable KV-Cache (recompute full forward pass each step)\n";
    std::cout << "      --micro              Use micro GPT-2 model (weights/micro_gpt2_weights.safetensors)\n";
    std::cout << "      --weights <path>     Path to .safetensors weights file\n";
    std::cout << "      --config <path>      Path to model config.json\n";
    std::cout << "      --vocab <path>       Path to vocab.json\n";
    std::cout << "      --merges <path>      Path to merges.txt\n";
    std::cout << "  -h, --help               Show this help message and exit\n\n";
    std::cout << "Interactive Commands (REPL mode):\n";
    std::cout << "  /help                    Display interactive commands and parameters\n";
    std::cout << "  /temp <float>            Set temperature\n";
    std::cout << "  /topk <int>              Set top-k\n";
    std::cout << "  /topp <float>            Set top-p\n";
    std::cout << "  /tokens <int>            Set max tokens\n";
    std::cout << "  /cache                   Toggle KV-Cache on/off\n";
    std::cout << "  /clear                   Clear console\n";
    std::cout << "  /exit or /quit           Exit application\n";
}

// ---------------------------------------------------------------------------
// Text Generation Engine
// ---------------------------------------------------------------------------

static GenerationStats generate_stream(
    const bmgpt::Model& model,
    const bmgpt::Tokenizer& tokenizer,
    bmgpt::Sampler& sampler,
    const std::string& prompt,
    const bmgpt::SamplingConfig& sampling_cfg,
    size_t max_tokens,
    bool use_kv_cache,
    std::ostream& out
) {
    GenerationStats stats;
    g_interrupted.store(false);

    // 1. Encode prompt
    std::vector<int32_t> prompt_tokens = tokenizer.encode(prompt);
    if (prompt_tokens.empty()) {
        prompt_tokens.push_back(tokenizer.eos_token_id());
    }
    stats.prompt_tokens = prompt_tokens.size();

    const size_t max_ctx = model.config().context_length;
    if (stats.prompt_tokens >= max_ctx) {
        out << "\n[Error: Prompt length (" << stats.prompt_tokens
            << ") exceeds model context length (" << max_ctx << ")]\n";
        return stats;
    }

    auto t_start = std::chrono::steady_clock::now();

    // 2. Initialize KV-Cache if enabled
    std::unique_ptr<bmgpt::KVCache> kv_cache;
    if (use_kv_cache) {
        kv_cache = std::make_unique<bmgpt::KVCache>(model.n_layers());
        kv_cache->reserve(max_ctx, model.config().d_model);
    }

    // 3. Prefill step
    std::vector<int32_t> current_tokens = prompt_tokens;
    bmgpt::Tensor logits = model.forward(current_tokens, kv_cache.get());
    int32_t next_token = sampler.sample(logits, sampling_cfg);

    auto t_first_token = std::chrono::steady_clock::now();
    stats.ttft_ms = std::chrono::duration<double, std::milli>(t_first_token - t_start).count();

    // If prefill immediately yields EOS, stop
    if (next_token == tokenizer.eos_token_id()) {
        auto t_end = std::chrono::steady_clock::now();
        stats.total_time_s = std::chrono::duration<double>(t_end - t_start).count();
        return stats;
    }

    // Stream first generated token
    out << tokenizer.decode({next_token}) << std::flush;
    current_tokens.push_back(next_token);
    stats.generated_tokens++;

    auto t_decode_start = std::chrono::steady_clock::now();

    // 4. Autoregressive decode loop
    for (size_t step = 1; step < max_tokens; ++step) {
        if (g_interrupted.load()) {
            stats.interrupted = true;
            break;
        }

        if (current_tokens.size() >= max_ctx) {
            break;
        }

        if (use_kv_cache) {
            std::vector<int32_t> step_input = {next_token};
            bmgpt::Tensor step_logits = model.forward(step_input, kv_cache.get());
            next_token = sampler.sample(step_logits, sampling_cfg);
        } else {
            bmgpt::Tensor step_logits = model.forward(current_tokens, nullptr);
            next_token = sampler.sample(step_logits, sampling_cfg);
        }

        if (next_token == tokenizer.eos_token_id()) {
            break;
        }

        out << tokenizer.decode({next_token}) << std::flush;
        current_tokens.push_back(next_token);
        stats.generated_tokens++;
    }

    auto t_end = std::chrono::steady_clock::now();
    stats.total_time_s  = std::chrono::duration<double>(t_end - t_start).count();
    stats.decode_time_s = std::chrono::duration<double>(t_end - t_decode_start).count();

    if (stats.total_time_s > 0.0 && stats.generated_tokens > 0) {
        stats.total_tok_per_s = static_cast<double>(stats.generated_tokens) / stats.total_time_s;
    }
    if (stats.decode_time_s > 0.0 && stats.generated_tokens > 1) {
        stats.decode_tok_per_s = static_cast<double>(stats.generated_tokens - 1) / stats.decode_time_s;
    }

    return stats;
}

static void print_stats(const GenerationStats& stats, bool use_cache) {
    std::cout << "\n\n";
    std::cout << "----------------------------------------------------------------------\n";
    std::cout << "[Metrics] Prompt: " << stats.prompt_tokens << " tokens | Generated: "
              << stats.generated_tokens << " tokens\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "          TTFT: " << stats.ttft_ms << " ms | Total: "
              << stats.total_time_s << " s\n";
    std::cout << "          Throughput: " << stats.total_tok_per_s << " tok/s";
    if (stats.generated_tokens > 1) {
        std::cout << " (Decode: " << stats.decode_tok_per_s << " tok/s)";
    }
    std::cout << " | KV-Cache: " << (use_cache ? "ON" : "OFF");
    if (stats.interrupted) {
        std::cout << " [INTERRUPTED]";
    }
    std::cout << "\n----------------------------------------------------------------------\n\n";
}

} // namespace

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
#ifdef _WIN32
    // Enable UTF-8 console output and input on Windows
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    std::signal(SIGINT, handle_sigint);

    CliOptions opt;

    // Parse CLI arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if ((arg == "-p" || arg == "--prompt") && i + 1 < argc) {
            opt.prompt = argv[++i];
            opt.interactive = false;
        } else if ((arg == "-m" || arg == "--max-tokens") && i + 1 < argc) {
            opt.max_tokens = static_cast<size_t>(std::stoul(argv[++i]));
        } else if ((arg == "-t" || arg == "--temp") && i + 1 < argc) {
            opt.temperature = std::stof(argv[++i]);
        } else if ((arg == "-k" || arg == "--top-k") && i + 1 < argc) {
            opt.top_k = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--top-p" && i + 1 < argc) {
            opt.top_p = std::stof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            opt.seed = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if (arg == "--no-cache") {
            opt.use_cache = false;
        } else if (arg == "--micro") {
            opt.micro_mode = true;
        } else if (arg == "--weights" && i + 1 < argc) {
            opt.weights_path = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            opt.config_path = argv[++i];
        } else if (arg == "--vocab" && i + 1 < argc) {
            opt.vocab_path = argv[++i];
        } else if (arg == "--merges" && i + 1 < argc) {
            opt.merges_path = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    print_banner();

    // 1. Resolve weights file
    if (opt.weights_path.empty()) {
        if (opt.micro_mode) {
            opt.weights_path = resolve_first_existing({
                "weights/micro_gpt2_weights.safetensors",
                "../weights/micro_gpt2_weights.safetensors",
                "../../weights/micro_gpt2_weights.safetensors"
            });
        } else {
            opt.weights_path = resolve_first_existing({
                "weights/gpt2_weights.safetensors",
                "../weights/gpt2_weights.safetensors",
                "../../weights/gpt2_weights.safetensors",
                "weights/micro_gpt2_weights.safetensors",
                "../weights/micro_gpt2_weights.safetensors"
            });
        }
    }

    if (opt.weights_path.empty() || !file_exists(opt.weights_path)) {
        std::cerr << "[Error] Weights file not found: " << opt.weights_path << "\n"
                  << "Please specify valid weights via --weights <path>.\n";
        return 1;
    }

    // 2. Resolve vocab and merges
    if (opt.vocab_path.empty()) {
        opt.vocab_path = resolve_first_existing({
            "weights/vocab.json",
            "../weights/vocab.json",
            "../../weights/vocab.json"
        });
    }
    if (opt.merges_path.empty()) {
        opt.merges_path = resolve_first_existing({
            "weights/merges.txt",
            "../weights/merges.txt",
            "../../weights/merges.txt"
        });
    }

    if (opt.vocab_path.empty() || !file_exists(opt.vocab_path)) {
        std::cerr << "[Error] vocab.json not found. Please specify via --vocab <path>.\n";
        return 1;
    }
    if (opt.merges_path.empty() || !file_exists(opt.merges_path)) {
        std::cerr << "[Error] merges.txt not found. Please specify via --merges <path>.\n";
        return 1;
    }

    // 3. Resolve model configuration
    bmgpt::ModelConfig config;
    bool config_loaded = false;

    if (!opt.config_path.empty() && file_exists(opt.config_path)) {
        config_loaded = parse_json_config(opt.config_path, config);
    }

    if (!config_loaded) {
        std::string auto_config = resolve_first_existing({
            opt.micro_mode ? "weights/micro_gpt2_config.json" : "weights/gpt2_config.json",
            opt.micro_mode ? "../weights/micro_gpt2_config.json" : "../weights/gpt2_config.json",
            opt.micro_mode ? "../../weights/micro_gpt2_config.json" : "../../weights/gpt2_config.json"
        });
        if (!auto_config.empty()) {
            config_loaded = parse_json_config(auto_config, config);
        }
    }

    // If still not loaded, determine from weights filename or default to 124M
    if (!config_loaded) {
        if (opt.weights_path.find("micro") != std::string::npos || opt.micro_mode) {
            config.n_layers       = 2;
            config.n_heads        = 2;
            config.d_model        = 64;
            config.vocab_size     = 256;
            config.context_length = 64;
            config.d_ff           = 256;
            config.eps            = 1e-5f;
        } else {
            config.n_layers       = 12;
            config.n_heads        = 12;
            config.d_model        = 768;
            config.vocab_size     = 50257;
            config.context_length = 1024;
            config.d_ff           = 3072;
            config.eps            = 1e-5f;
        }
    }

    std::cout << "[System] Loading Tokenizer...\n"
              << "         Vocab : " << opt.vocab_path << "\n"
              << "         Merges: " << opt.merges_path << "\n";
    std::unique_ptr<bmgpt::Tokenizer> tokenizer;
    try {
        tokenizer = std::make_unique<bmgpt::Tokenizer>(opt.vocab_path, opt.merges_path);
    } catch (const std::exception& e) {
        std::cerr << "[Error] Failed to initialize Tokenizer: " << e.what() << "\n";
        return 1;
    }

    std::cout << "[System] Opening weights: " << opt.weights_path << "\n";
    std::unique_ptr<bmgpt::WeightLoader> loader;
    try {
        loader = std::make_unique<bmgpt::WeightLoader>(opt.weights_path);
    } catch (const std::exception& e) {
        std::cerr << "[Error] Failed to load weights: " << e.what() << "\n";
        return 1;
    }

    // Auto-adjust vocab_size if micro weights has smaller vocab
    if (loader->has("wte.weight")) {
        bmgpt::Tensor wte = loader->load("wte.weight");
        if (wte.shape().size() == 2) {
            config.vocab_size = wte.shape()[0];
            config.d_model    = wte.shape()[1];
            if (config.d_model == 64) {
                config.n_heads = 2;
                config.d_ff    = 256;
            }
        }
    }

    std::cout << "[System] Constructing GPT-2 Model (Layers: " << config.n_layers
              << ", Heads: " << config.n_heads << ", D_Model: " << config.d_model
              << ", Vocab: " << config.vocab_size << ")...\n";

    auto t_load_start = std::chrono::steady_clock::now();
    std::unique_ptr<bmgpt::Model> model;
    try {
        model = std::make_unique<bmgpt::Model>(*loader, config);
    } catch (const std::exception& e) {
        std::cerr << "[Error] Failed to construct Model: " << e.what() << "\n";
        return 1;
    }
    auto t_load_end = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t_load_end - t_load_start).count();
    std::cout << "[System] Model loaded successfully in " << std::fixed << std::setprecision(2)
              << load_s << " s.\n";
    std::cout << "         KV-Cache : " << (opt.use_cache ? "ENABLED" : "DISABLED") << "\n";
    std::cout << "         Sampler  : Temp=" << opt.temperature
              << ", Top-K=" << opt.top_k
              << ", Top-P=" << opt.top_p << "\n\n";

    bmgpt::Sampler sampler(opt.seed);
    bmgpt::SamplingConfig sampling_cfg;
    sampling_cfg.temperature = opt.temperature;
    sampling_cfg.top_k       = opt.top_k;
    sampling_cfg.top_p       = opt.top_p;
    sampling_cfg.seed        = opt.seed;

    // Mode 1: Single-shot prompt
    if (!opt.interactive) {
        std::cout << "Prompt: " << opt.prompt << "\n";
        std::cout << "Output: " << std::flush;
        GenerationStats stats = generate_stream(
            *model, *tokenizer, sampler, opt.prompt, sampling_cfg,
            opt.max_tokens, opt.use_cache, std::cout);
        print_stats(stats, opt.use_cache);
        return 0;
    }

    // Mode 2: Interactive REPL
    std::cout << "----------------------------------------------------------------------\n";
    std::cout << "Interactive REPL ready! Type your prompt or /help for commands.\n";
    std::cout << "Press Ctrl+C to abort current generation, or type /quit to exit.\n";
    std::cout << "----------------------------------------------------------------------\n\n";

    std::string line;
    while (true) {
        std::cout << ">>> " << std::flush;
        if (!std::getline(std::cin, line)) {
            break;
        }

        // Trim leading / trailing spaces
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            continue;
        }
        size_t last = line.find_last_not_of(" \t\r\n");
        line = line.substr(first, last - first + 1);

        // Command handling
        if (line == "/exit" || line == "/quit") {
            std::cout << "Goodbye!\n";
            break;
        } else if (line == "/clear") {
#ifdef _WIN32
            std::system("cls");
#else
            std::system("clear");
#endif
            continue;
        } else if (line == "/help") {
            print_usage(argv[0]);
            std::cout << "\nCurrent Parameters:\n"
                      << "  temperature : " << sampling_cfg.temperature << "\n"
                      << "  top_k       : " << sampling_cfg.top_k << "\n"
                      << "  top_p       : " << sampling_cfg.top_p << "\n"
                      << "  max_tokens  : " << opt.max_tokens << "\n"
                      << "  kv_cache    : " << (opt.use_cache ? "ON" : "OFF") << "\n\n";
            continue;
        } else if (line == "/cache") {
            opt.use_cache = !opt.use_cache;
            std::cout << "[System] KV-Cache is now " << (opt.use_cache ? "ON" : "OFF") << ".\n\n";
            continue;
        } else if (line.rfind("/temp ", 0) == 0) {
            try {
                sampling_cfg.temperature = std::stof(line.substr(6));
                std::cout << "[System] Temperature set to " << sampling_cfg.temperature << ".\n\n";
            } catch (...) {
                std::cout << "[Error] Invalid temperature value.\n\n";
            }
            continue;
        } else if (line.rfind("/topk ", 0) == 0) {
            try {
                sampling_cfg.top_k = static_cast<size_t>(std::stoul(line.substr(6)));
                std::cout << "[System] Top-K set to " << sampling_cfg.top_k << ".\n\n";
            } catch (...) {
                std::cout << "[Error] Invalid top-k value.\n\n";
            }
            continue;
        } else if (line.rfind("/topp ", 0) == 0) {
            try {
                sampling_cfg.top_p = std::stof(line.substr(6));
                std::cout << "[System] Top-P set to " << sampling_cfg.top_p << ".\n\n";
            } catch (...) {
                std::cout << "[Error] Invalid top-p value.\n\n";
            }
            continue;
        } else if (line.rfind("/tokens ", 0) == 0) {
            try {
                opt.max_tokens = static_cast<size_t>(std::stoul(line.substr(8)));
                std::cout << "[System] Max tokens set to " << opt.max_tokens << ".\n\n";
            } catch (...) {
                std::cout << "[Error] Invalid max tokens value.\n\n";
            }
            continue;
        }

        // Run generation
        std::cout << "\n";
        GenerationStats stats = generate_stream(
            *model, *tokenizer, sampler, line, sampling_cfg,
            opt.max_tokens, opt.use_cache, std::cout);
        print_stats(stats, opt.use_cache);
    }

    return 0;
}
