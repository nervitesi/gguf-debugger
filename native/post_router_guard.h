#pragma once

#include "ggml.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Qwen2MoE at the pinned upstream revision has no top-k renormalization.
// Its last router producer is GET_ROWS, or SCALE when expert_weights_scale
// in runtime hparams is neither zero nor one. Preserve that entire group before reading IDs.
// This validates graph dependencies, not merely labels or a later consumer.
struct post_router_guard {
    struct route_state {
        ggml_tensor * ids = nullptr;
        ggml_tensor * terminal = nullptr;
        ggml_tensor * remap = nullptr;
        bool checked = false;
    };
    std::vector<route_state> routes;
    float scale = 0;
    bool compact = false;
    size_t queued = 0, validated = 0, expert_nodes_authorized = 0, local_maps_authorized = 0;

    static int named_block(const ggml_tensor * t, const std::string & prefix) {
        const std::string name(t->name);
        if (name.rfind(prefix, 0) != 0) return -1;
        const auto suffix = name.substr(prefix.size());
        if (suffix.empty() || suffix.size() > 3 || suffix.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("invalid post-router block label");
        const auto block = std::stoi(suffix);
        if (block > 255) throw std::runtime_error("post-router block exceeds 255");
        return block;
    }
    bool scaled() const { return scale != 0 && scale != 1; }
    void configure(size_t layers, float weight_scale, bool is_compact) {
        if (layers < 1 || layers > 256 || !std::isfinite(weight_scale))
            throw std::runtime_error("unsupported post-router dimensions or scale");
        routes.assign(layers, {}); scale = weight_scale; compact = is_compact;
    }
    void begin() {
        for (const auto & route : routes)
            if (route.ids && !route.checked) throw std::runtime_error("unresolved post-router IDs from previous epoch");
        routes.assign(routes.size(), {});
    }
    route_state & at(int block) {
        if (block < 0 || size_t(block) >= routes.size()) throw std::runtime_error("post-router block outside model");
        return routes[block];
    }
    void enqueue(ggml_tensor * ids, int block) {
        auto & route = at(block);
        if (route.ids || ids->type != GGML_TYPE_I32 || ids->op != GGML_OP_VIEW ||
            ids->ne[0] < 1 || ids->ne[0] > 64 || ids->ne[1] < 1 || ids->ne[1] > 64 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            !ids->src[0] || ids->src[0]->op != GGML_OP_ARGSORT || !ids->src[0]->src[0] ||
            ids->src[0]->src[0]->op != GGML_OP_SOFT_MAX || ids->src[0]->src[0]->type != GGML_TYPE_F32)
            throw std::runtime_error("unsupported or repeated post-router original IDs");
        route.ids = ids; ++queued;
    }
    int terminal(ggml_tensor * t) {
        const int block = named_block(t, scaled() ? "ffn_moe_weights_scaled-" : "ffn_moe_weights-");
        if (block < 0) return -1;
        auto & route = at(block);
        auto * rows = t;
        if (scaled()) {
            float params[2]; std::memcpy(params, t->op_params, sizeof(params));
            if (t->op != GGML_OP_SCALE || params[0] != scale || params[1] != 0 || !t->src[0])
                throw std::runtime_error("post-router SCALE does not match exact runtime float32 hparams");
            rows = t->src[0];
        }
        auto * ids = route.ids;
        if (route.checked || !ids || rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 ||
            rows->src[1] != ids || !rows->src[0] || rows->src[0]->op != GGML_OP_RESHAPE ||
            rows->src[0]->src[0] != ids->src[0]->src[0] ||
            t->type != GGML_TYPE_F32 || t->ne[0] != 1 || t->ne[1] != ids->ne[0] || t->ne[2] != ids->ne[1] || t->ne[3] != 1)
            throw std::runtime_error("post-router terminal has unverified original-ID/probability dependencies");
        if (route.terminal && route.terminal != t) throw std::runtime_error("post-router terminal pointer changed");
        route.terminal = t; return block;
    }
    int completed(ggml_tensor * t) const {
        for (size_t i = 0; i < routes.size(); ++i) if (routes[i].terminal == t && !routes[i].checked) return int(i);
        return -1;
    }
    void checked(int block) {
        auto & route = at(block);
        if (!route.terminal || route.checked) throw std::runtime_error("unprepared or repeated post-router validation");
        route.checked = true; ++validated;
    }
    void authorize(ggml_tensor * t) {
        // Local indexing is unsafe before coverage is known, even before an
        // expert matmul. Router GET_ROWS reads F32 probabilities, never I32.
        if (t->op == GGML_OP_GET_ROWS && t->src[0] && t->src[0]->type == GGML_TYPE_I32) {
            for (auto & route : routes) if (route.ids && t->src[1] == route.ids) {
                if (!compact || !route.checked || route.remap)
                    throw std::runtime_error("local expert indexing before post-router validation");
                route.remap = t; ++local_maps_authorized; return;
            }
            throw std::runtime_error("local expert indexing has unknown original IDs");
        }
        if (t->op != GGML_OP_MUL_MAT_ID) return;
        int block = -1;
        for (const auto * prefix : {"ffn_moe_up-", "ffn_moe_gate-", "ffn_moe_down-"}) {
            const int candidate = named_block(t, prefix); if (candidate >= 0) block = candidate;
        }
        auto & route = at(block);
        const auto * ids = t->src[2];
        const bool local = compact && ids && ids->op == GGML_OP_RESHAPE && ids->src[0] == route.remap && route.remap;
        if (!route.checked || (compact ? !local : ids != route.ids))
            throw std::runtime_error("expert product before post-router validation or with substituted IDs");
        ++expert_nodes_authorized;
    }
    void finish() const {
        for (const auto & route : routes) if (!route.ids || !route.checked)
            throw std::runtime_error("post-router guard did not validate every model block");
    }
};
