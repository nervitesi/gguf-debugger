#pragma once
#include "post_router_guard.h"
#include <algorithm>
#include <string>
#include <vector>

// The pinned router's interior is intentionally unavailable in this mode.
// Exact names also keep a request for block 1 from stopping in block 10.
inline bool live_guard_product(const std::string & name) {
    for (const std::string prefix : {"ffn_moe_up-", "ffn_moe_gate-", "ffn_moe_down-"}) {
        if (name.rfind(prefix,0)!=0) continue;
        const auto block=name.substr(prefix.size());
        return !block.empty() && block.size()<=3 && block.find_first_not_of("0123456789")==std::string::npos &&
            (block.size()==1 || block[0]!='0') && std::stoi(block)<=255;
    }
    return false;
}
inline bool live_guard_filter(const std::string & name) {
    return name=="ffn_moe_topk-" || live_guard_product(name);
}
inline bool live_guard_match(const std::string & name, const std::vector<std::string> & filters) {
    return std::any_of(filters.begin(),filters.end(),[&](const std::string & filter) {
        return filter=="ffn_moe_topk-" ? name.rfind(filter,0)==0 : name==filter;
    });
}
