#pragma once

#include "ggml.h"
#include <stdexcept>
#include <string>
#include <unordered_set>

// Routing IDs are an output of the fused Metal router as well as an input to
// three expert products. Snapshot at the first product, while those IDs remain
// live, rather than cutting the router graph at its intermediate VIEW.
struct deferred_route_capture {
    std::unordered_set<ggml_tensor *> pending;
    size_t queued = 0, captured = 0;

    static bool route(const ggml_tensor * t) {
        const std::string name(t->name), prefix="ffn_moe_topk-";
        if (name.rfind(prefix,0)!=0) return false;
        const std::string suffix=name.substr(prefix.size());
        if (suffix.empty() || suffix.size()>3 || suffix.find_first_not_of("0123456789")!=std::string::npos || std::stoi(suffix)>255)
            throw std::runtime_error("unsupported deferred routing node name");
        return true;
    }
    void begin() const {
        if (!pending.empty()) throw std::runtime_error("unresolved deferred route from a previous graph epoch");
    }
    void enqueue(ggml_tensor * t) {
        if (!route(t) || t->type!=GGML_TYPE_I32 || t->ne[0]<1 || t->ne[0]>64 || t->ne[1]<1 || t->ne[1]>64 || t->ne[2]!=1 || t->ne[3]!=1)
            throw std::runtime_error("deferred routing needs complete I32 single-sequence batches of at most64 rows/slots");
        if (pending.size()>=256) throw std::runtime_error("deferred route inventory exceeds256 nodes");
        if (pending.insert(t).second) ++queued;
    }
    ggml_tensor * source(ggml_tensor * consumer) const {
        if (consumer->op!=GGML_OP_MUL_MAT_ID || !consumer->src[2]) return nullptr;
        auto * ids=consumer->src[2];
        return pending.count(ids) ? ids : nullptr;
    }
    void complete(ggml_tensor * ids) {
        if (pending.erase(ids)!=1) throw std::runtime_error("unknown or repeated deferred routing snapshot");
        ++captured;
    }
    void finish() const {
        if (!pending.empty()) throw std::runtime_error("deferred routing IDs have no observed first expert-matmul consumer");
    }
};
