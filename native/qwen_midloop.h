#pragma once

#include "llama.h"
#include <cmath>
#include <stdexcept>
#include <vector>

struct midloop_config {
    int first = 10;
    int last = 13;
    int iterations = 1;
    float mixing = 1.0f;
    bool sham = false;
};

struct midloop_slot {
    int physical;
    int iteration;
};

inline std::vector<midloop_slot> midloop_schedule(int layers, midloop_config config) {
    if (layers < 3 || layers > 64 || config.first < 1 || config.last < config.first ||
        config.last >= layers - 1 || config.iterations < 1 || config.iterations > 4 ||
        !std::isfinite(config.mixing) || config.mixing <= 0 || config.mixing > 1 ||
        (config.iterations == 1 && (config.mixing != 1 || config.sham)))
        throw std::invalid_argument("invalid intermediate-layer loop configuration");
    std::vector<midloop_slot> result;
    for (int layer = 0; layer < layers; ++layer) {
        if (layer == config.first) {
            for (int iteration = 0; iteration < config.iterations; ++iteration)
                for (int physical = config.first; physical <= config.last; ++physical)
                    result.push_back({physical, iteration});
            layer = config.last;
        } else {
            result.push_back({layer, 0});
        }
    }
    return result;
}

llama_model * load_qwen_midloop(const char * path, llama_model_params params, midloop_config config);
