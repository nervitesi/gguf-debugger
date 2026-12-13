#pragma once
#include "qwen_loop_variants.h"

struct cache_loop_config {
    loop_variant_config loop;
    std::string policy = "separate";
};

inline std::vector<midloop_slot> cache_loop_schedule(int layers, const cache_loop_config & config) {
    auto schedule = loop_variant_schedule(layers, config.loop);
    if (config.loop.mode != "block" || config.loop.momentum != 0 || config.loop.sham ||
        (config.policy != "separate" && config.policy != "canonical_first" && config.policy != "canonical_last"))
        throw std::invalid_argument("cache comparison supports block recurrence and three explicit KV policies");
    return schedule;
}

inline std::vector<midloop_slot> cache_loop_storage(int layers, const cache_loop_config & config) {
    auto schedule = cache_loop_schedule(layers, config);
    if (config.policy == "separate") return schedule;
    std::vector<midloop_slot> physical;
    for (int i = 0; i < layers; ++i) physical.push_back({i, 0});
    return physical;
}

inline int cache_loop_evaluations(int layers, const cache_loop_config & config) {
    const auto schedule = cache_loop_schedule(layers, config);
    return schedule.size() + ((config.loop.iterations > 1 && config.policy != "separate")
        ? config.loop.last - config.loop.first + 1 : 0);
}

llama_model * load_qwen_cache_loop(const char * path, llama_model_params params, cache_loop_config config);
