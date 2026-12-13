#include "live_guard_points.h"
#include <iostream>
static void require(bool value) {if (!value) throw std::runtime_error("live guard point assertion failed");}
int main() {
    try {
        for (const auto * name:{"ffn_moe_up-0","ffn_moe_gate-1","ffn_moe_down-255"}) require(live_guard_product(name));
        for (const auto * name:{"ffn_moe_gate-01","ffn_moe_gate-256","ffn_moe_gate-1 (reshaped)","ffn_moe_gate-","ffn_moe_gate", "ffn_moe_topk-0", "ffn_moe_weights-0", "path_local_ids-0", "result_output"})
            require(!live_guard_product(name));
        require(live_guard_filter("ffn_moe_topk-"));require(!live_guard_filter("ffn_moe_argsort-0"));
        require(live_guard_match("ffn_moe_gate-1",{"ffn_moe_gate-1"}));
        require(!live_guard_match("ffn_moe_gate-10",{"ffn_moe_gate-1"}));
        require(!live_guard_match("ffn_moe_gate-1 (reshaped)",{"ffn_moe_gate-1"}));
        require(live_guard_match("ffn_moe_topk-23",{"ffn_moe_topk-"}));
        std::cout << "exact FFN product points exclude router internals,aliases and substring collisions\n";return 0;
    } catch(const std::exception & error) {std::cerr << error.what() << '\n';return 1;}
}
