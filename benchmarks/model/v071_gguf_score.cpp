// Score cached token IDs with the official llama.cpp runtime (Windows, v1.1.1 ABI).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "ggml-backend.h"
#include "llama.h"

template<class Function>
Function symbol(HMODULE library, const char* name) {
    auto address = GetProcAddress(library, name);
    if (!address) {
        throw std::runtime_error(std::string("missing runtime symbol: ") + name);
    }
    return reinterpret_cast<Function>(address);
}

int main(int argc, char** argv) try {
    if (argc < 5 || argc > 6) {
        throw std::runtime_error("usage: gguf-score DLL-DIR MODEL TOKEN-WINDOWS GPU-LAYERS [tail|choices|generate]");
    }
    const std::string mode = argc == 6 ? argv[5] : "matched";
    if (mode != "matched" && mode != "tail" && mode != "choices" && mode != "generate") {
        throw std::runtime_error("unknown token scoring mode");
    }
    if (!SetDllDirectoryA(argv[1])) {
        throw std::runtime_error("unable to set DLL directory");
    }
    auto llama = LoadLibraryA("llama.dll");
    auto backend = LoadLibraryA("ggml.dll");
    if (!llama || !backend) {
        throw std::runtime_error("unable to load llama.dll or ggml.dll");
    }
    symbol<decltype(&ggml_backend_load_all_from_path)>(backend, "ggml_backend_load_all_from_path")(argv[1]);
    symbol<decltype(&llama_backend_init)>(llama, "llama_backend_init")();
    auto model_params = symbol<decltype(&llama_model_default_params)>(llama, "llama_model_default_params")();
    model_params.n_gpu_layers = std::stoi(argv[4]);
    const auto load = symbol<decltype(&llama_model_load_from_file)>(llama, "llama_model_load_from_file");
    const auto free_model = symbol<decltype(&llama_model_free)>(llama, "llama_model_free");
    auto model = std::unique_ptr<llama_model, decltype(free_model)>(load(argv[2], model_params), free_model);
    if (!model) {
        throw std::runtime_error("unable to load GGUF");
    }
    std::ifstream input(argv[3]);
    if (!input) {
        throw std::runtime_error("unable to read token windows");
    }
    const auto vocab = symbol<decltype(&llama_model_get_vocab)>(llama, "llama_model_get_vocab")(model.get());
    const int vocabulary = symbol<decltype(&llama_vocab_n_tokens)>(llama, "llama_vocab_n_tokens")(vocab);
    auto settings = symbol<decltype(&llama_context_default_params)>(llama, "llama_context_default_params")();
    settings.n_ctx = mode == "tail" ? 4096 : mode == "matched" ? 544 : 2048;
    settings.n_batch = 512;
    settings.n_ubatch = 128;
    settings.n_seq_max = 1;
    settings.n_threads = settings.n_threads_batch = 6;
    const auto make_context = symbol<decltype(&llama_init_from_model)>(llama, "llama_init_from_model");
    const auto free_context = symbol<decltype(&llama_free)>(llama, "llama_free");
    auto context = std::unique_ptr<llama_context, decltype(free_context)>(
        make_context(model.get(), settings), free_context);
    if (!context) {
        throw std::runtime_error("unable to create GGUF inference context");
    }
    const auto memory = symbol<decltype(&llama_get_memory)>(llama, "llama_get_memory")(context.get());
    const auto clear = symbol<decltype(&llama_memory_clear)>(llama, "llama_memory_clear");
    const auto decode = symbol<decltype(&llama_decode)>(llama, "llama_decode");
    const auto logits = symbol<decltype(&llama_get_logits_ith)>(llama, "llama_get_logits_ith");
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream tokens(line);
        int requested_targets = 512;
        if (mode != "matched" && (!(tokens >> requested_targets) || requested_targets < 1)) {
            throw std::runtime_error("expected a positive number of targets");
        }
        const bool generate = mode == "generate";
        const bool prefix = generate || mode == "choices";
        llama_token eos = -1;
        if (generate && (!(tokens >> eos) || eos < 0 || eos >= vocabulary)) {
            throw std::runtime_error("expected a generation stop token inside the vocabulary");
        }
        std::vector<llama_token> choices;
        if (mode == "choices") {
            for (int i = 0; i < requested_targets; ++i) {
                llama_token id;
                if (!(tokens >> id) || id < 0 || id >= vocabulary) {
                    throw std::runtime_error("choice token outside GGUF vocabulary");
                }
                choices.push_back(id);
            }
        }
        std::vector<llama_token> ids;
        for (llama_token id; tokens >> id;) {
            if (id < 0 || id >= vocabulary) {
                throw std::runtime_error("token outside GGUF vocabulary");
            }
            ids.push_back(id);
        }
        if (mode == "matched" && ids.size() != 513) {
            throw std::runtime_error("expected exactly 513 tokens in each cached window");
        }
        const int count = static_cast<int>(ids.size()) - (prefix ? 0 : 1);
        if (count < 1 || count > static_cast<int>(settings.n_ctx)
                || (generate && count + requested_targets > static_cast<int>(settings.n_ctx))
                || (!prefix && requested_targets > count)) {
            throw std::runtime_error("invalid input window length");
        }
        clear(memory, true);
        double loss = 0.;
        const int first = prefix ? count - 1 : count - requested_targets;
        llama_token predicted = -1;
        for (int start = 0; start < count; start += 128) {
            const int batch_size = std::min(128, count - start);
            std::vector<llama_pos> positions(batch_size);
            std::vector<int8_t> requested(batch_size);
            for (int i = 0; i < batch_size; ++i) {
                positions[i] = start + i;
                requested[i] = (start + i >= first);
            }
            llama_batch batch{batch_size, ids.data() + start, nullptr, positions.data(), nullptr, nullptr, requested.data()};
            if (decode(context.get(), batch)) {
                throw std::runtime_error("llama_decode failed");
            }
            for (int i = std::max(0, first - start); i < batch_size; ++i) {
                const float* probabilities = logits(context.get(), i);
                if (!probabilities) {
                    throw std::runtime_error("missing output logits");
                }
                const auto peak_token = std::max_element(probabilities, probabilities + vocabulary);
                if (generate) {
                    predicted = static_cast<llama_token>(peak_token - probabilities);
                    continue;
                }
                const float peak = *peak_token;
                double mass = 0.;
                for (int j = 0; j < vocabulary; ++j) {
                    mass += std::exp(probabilities[j] - peak);
                }
                const double normalizer = std::log(mass) + peak;
                if (mode == "choices") {
                    for (const auto id : choices) {
                        std::cout << std::setprecision(16) << probabilities[id] - normalizer << ","
                                  << (id == peak_token - probabilities) << " ";
                    }
                    std::cout << std::endl;
                } else {
                    loss += normalizer - probabilities[ids[start + i + 1]];
                }
            }
        }
        if (generate) {
            for (int i = 0; i < requested_targets && predicted != eos; ++i) {
                std::cout << predicted << ' ';
                if (i + 1 == requested_targets) break;
                llama_pos position = count + i;
                int8_t request = 1;
                llama_batch batch{1, &predicted, nullptr, &position, nullptr, nullptr, &request};
                if (decode(context.get(), batch)) {
                    throw std::runtime_error("llama_decode failed during generation");
                }
                const float* probabilities = logits(context.get(), 0);
                if (!probabilities) {
                    throw std::runtime_error("missing generation logits");
                }
                predicted = static_cast<llama_token>(
                    std::max_element(probabilities, probabilities + vocabulary) - probabilities);
            }
            std::cout << std::endl;
        } else if (mode != "choices") {
            std::cout << std::setprecision(16) << loss << "," << requested_targets << std::endl;
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
