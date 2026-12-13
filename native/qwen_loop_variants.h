#pragma once

#include "qwen_midloop.h"
#include <string>

struct loop_variant_config {
    int first = 10;
    int last = 13;
    int iterations = 1;
    float mixing = 1.0f;
    bool sham = false;
    std::string mode = "block";
    float momentum = 0.0f;
    float anchor = 0.0f;
};

inline std::vector<midloop_slot> loop_variant_schedule(int layers, loop_variant_config config) {
    auto block = midloop_schedule(layers, {config.first, config.last, config.iterations,
                                         config.mixing, config.sham});
    if ((config.mode != "block" && config.mode != "layer") ||
        !std::isfinite(config.momentum) || config.momentum < 0 || config.momentum > 0.9f ||
        !std::isfinite(config.anchor) || config.anchor < 0 || config.anchor > 1 ||
        (config.iterations == 1 && config.momentum != 0))
        throw std::invalid_argument("invalid loop mode, momentum or anchor");
    if (config.mode == "block") return block;
    std::vector<midloop_slot> result;
    for (int physical = 0; physical < layers; ++physical) {
        const int count = physical >= config.first && physical <= config.last ? config.iterations : 1;
        for (int iteration = 0; iteration < count; ++iteration)
            result.push_back({physical, iteration});
    }
    return result;
}

llama_model * load_qwen_loop_variant(const char * path, llama_model_params params, loop_variant_config config);
