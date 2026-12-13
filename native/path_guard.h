#pragma once

#include "tensor_capture.h"
#include "json.hpp"
#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// A compatibility adapter has empty, unexported matrix slots. Never let those
// slots become a silent approximation: synchronize and validate actual top-k IDs.
struct path_guard {
    bool enabled = false, active = false;
    int used = 0;
    size_t checks = 0, bytes = 0;
    std::vector<std::set<int32_t>> allowed;
    std::vector<size_t> rows;

    void configure(const nlohmann::json & mapping, int layers, int experts, int slots) {
        if (!mapping.is_array() || mapping.size() != static_cast<size_t>(layers) ||
            layers < 1 || layers > 256 || experts < 1 || experts > 1024 || slots < 1 || slots > 64 || slots > experts) {
            throw std::runtime_error("invalid path expert map dimensions");
        }
        allowed.resize(layers);
        for (int layer = 0; layer < layers; ++layer) {
            if (!mapping[layer].is_array() || mapping[layer].size() < static_cast<size_t>(slots))
                throw std::runtime_error("path map lacks required expert slots");
            for (const auto & entry : mapping[layer]) {
                if (!entry.is_number_integer()) throw std::runtime_error("non-integer path expert ID");
                const auto id = entry.get<int64_t>();
                if (id < 0 || id >= experts || !allowed[layer].insert(static_cast<int32_t>(id)).second)
                    throw std::runtime_error("invalid or duplicate path expert ID");
            }
        }
        used = slots;
        enabled = true;
    }
    int layer(const ggml_tensor * tensor) const {
        if (!enabled || !active) return -1;
        const std::string name(tensor->name), prefix = "ffn_moe_topk-";
        if (name.rfind(prefix, 0) != 0) return -1;
        const auto suffix = name.substr(prefix.size());
        if (suffix.empty() || suffix.size() > 3 || suffix.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("unrecognized path routing node");
        const int result = std::stoi(suffix);
        if (result >= static_cast<int>(allowed.size())) throw std::runtime_error("path routing block outside map");
        return result;
    }
    void begin() { if (enabled) { active = true; rows.assign(allowed.size(), 0); } }
    nlohmann::json check(ggml_tensor * tensor, int block) {
        const size_t count = ggml_nelements(tensor);
        if (tensor->type != GGML_TYPE_I32 || tensor->ne[0] != used || tensor->ne[1] < 1 || tensor->ne[1] > 64 ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1 || !tensor->data || count > 4096)
            throw std::runtime_error("unsupported path routing tensor layout");
        std::vector<uint8_t> payload(count * sizeof(int32_t));
        if (read_logical_prefix(tensor, payload.data(), count, sizeof(int32_t)) != count)
            throw std::runtime_error("incomplete path routing guard read");
        std::set<int32_t> selected;
        for (size_t i = 0; i < count; ++i) {
            const auto id = read_scalar<int32_t>(payload.data() + i*sizeof(int32_t));
            if (!allowed[block].count(id))
                throw std::runtime_error("path coverage missing expert " + std::to_string(id) + " in block " + std::to_string(block));
            selected.insert(id);
        }
        ++checks;
        bytes += payload.size();
        rows[block] += tensor->ne[1];
        return {{"event", "route_check"}, {"block", block}, {"row_count", tensor->ne[1]}, {"expert_ids", selected}};
    }
    void finish() {
        active = false;
        if (enabled && (rows.size() != allowed.size() || std::any_of(rows.begin(), rows.end(), [](size_t n) { return n == 0; })))
            throw std::runtime_error("path routing guard did not observe every model block");
    }
};
