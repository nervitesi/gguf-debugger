#include "deferred_route_capture.h"
#include <cstring>
#include <iostream>

static ggml_tensor ids(const char * name) {
    ggml_tensor t{};t.type=GGML_TYPE_I32;t.ne[0]=4;t.ne[1]=3;t.ne[2]=t.ne[3]=1;
    std::strncpy(t.name,name,sizeof(t.name)-1);return t;
}
template<class F>static void rejected(F f) {
    try { f(); } catch (const std::runtime_error &) { return; }
    throw std::runtime_error("missing deferred-route rejection");
}
int main() {
    try {
        auto route=ids("ffn_moe_topk-2"),same_name=ids("ffn_moe_topk-2");
        deferred_route_capture capture;capture.begin();capture.enqueue(&route);capture.enqueue(&route);
        if (capture.queued!=1) throw std::runtime_error("duplicate queue");
        ggml_tensor consumer{};consumer.op=GGML_OP_MUL_MAT_ID;consumer.src[2]=&same_name;
        if (capture.source(&consumer)) throw std::runtime_error("same-name alias substituted for original pointer");
        consumer.src[2]=&route;consumer.op=GGML_OP_MUL_MAT;
        if (capture.source(&consumer)) throw std::runtime_error("wrong operation accepted");
        consumer.op=GGML_OP_MUL_MAT_ID;
        if (capture.source(&consumer)!=&route) throw std::runtime_error("first exact consumer not found");
        rejected([&]{capture.finish();});rejected([&]{capture.begin();});
        capture.complete(&route);capture.finish();capture.begin();
        if (capture.captured!=1 || capture.source(&consumer)) throw std::runtime_error("resolved route still pending");
        rejected([&]{capture.complete(&route);});
        auto bad=ids("ffn_moe_topk-2");bad.type=GGML_TYPE_F32;rejected([&]{capture.enqueue(&bad);});
        bad=ids("ffn_moe_topk-2");bad.ne[1]=65;rejected([&]{capture.enqueue(&bad);});
        bad=ids("ffn_moe_topk-2");bad.ne[0]=0;rejected([&]{capture.enqueue(&bad);});
        bad=ids("ffn_moe_topk-256");rejected([&]{capture.enqueue(&bad);});
        bad=ids("ffn_moe_topk-2 extra");rejected([&]{capture.enqueue(&bad);});
        if (capture.queued!=capture.captured || !capture.pending.empty()) throw std::runtime_error("invalid route leaked into next epoch");
        std::cout << "exact pointer,first consumer,epoch lifetime and bounded shape checks passed\n";
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n';return 1; }
}
