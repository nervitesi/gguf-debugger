#include "post_router_guard.h"
#include <iostream>

static ggml_tensor tensor(ggml_type type, ggml_op op, const char * name, int a, int b, int c=1) {
    ggml_tensor t{}; t.type=type; t.op=op; t.ne[0]=a; t.ne[1]=b; t.ne[2]=c; t.ne[3]=1;
    std::strncpy(t.name,name,sizeof(t.name)-1); return t;
}
template<class F> static void rejected(F f) {
    try { f(); } catch (const std::runtime_error &) { return; }
    throw std::runtime_error("missing post-router rejection");
}
static void require(bool ok) { if (!ok) throw std::runtime_error("post-router assertion failed"); }
int main() {
    try {
        auto probs=tensor(GGML_TYPE_F32,GGML_OP_SOFT_MAX,"probs",3,2);
        auto sort=tensor(GGML_TYPE_I32,GGML_OP_ARGSORT,"argsort",3,2);sort.src[0]=&probs;
        auto ids=tensor(GGML_TYPE_I32,GGML_OP_VIEW,"ffn_moe_topk-0",2,2);ids.src[0]=&sort;
        auto reshaped=tensor(GGML_TYPE_F32,GGML_OP_RESHAPE,"probs3d",1,3,2);reshaped.src[0]=&probs;
        auto rows=tensor(GGML_TYPE_F32,GGML_OP_GET_ROWS,"ffn_moe_weights-0",1,2,2);rows.src[0]=&reshaped;rows.src[1]=&ids;
        auto expert=tensor(GGML_TYPE_F32,GGML_OP_MUL_MAT_ID,"ffn_moe_up-0",32,2);expert.src[2]=&ids;
        post_router_guard guard;guard.configure(1,0,false);guard.begin();guard.enqueue(&ids,0);
        rejected([&]{guard.authorize(&expert);});rejected([&]{guard.finish();});rejected([&]{guard.begin();});
        auto same_name=ids;rows.src[1]=&same_name;rejected([&]{guard.terminal(&rows);});rows.src[1]=&ids;
        auto other_probs=probs;reshaped.src[0]=&other_probs;rejected([&]{guard.terminal(&rows);});reshaped.src[0]=&probs;
        auto saved=rows.ne[2];rows.ne[2]=1;rejected([&]{guard.terminal(&rows);});rows.ne[2]=saved;
        require(guard.terminal(&rows)==0);require(guard.completed(&rows)==0);guard.checked(0);
        rejected([&]{guard.checked(0);});expert.src[2]=&same_name;rejected([&]{guard.authorize(&expert);});expert.src[2]=&ids;
        guard.authorize(&expert);guard.finish();require(guard.expert_nodes_authorized==1);guard.begin();
        guard.enqueue(&ids,0);rejected([&]{guard.enqueue(&ids,0);});
        auto map=tensor(GGML_TYPE_I32,GGML_OP_VIEW,"path_expert_map-0",1,3,2);
        auto remap=tensor(GGML_TYPE_I32,GGML_OP_GET_ROWS,"remap",1,2,2);remap.src[0]=&map;remap.src[1]=&ids;
        post_router_guard compact;compact.configure(1,0,true);compact.begin();compact.enqueue(&ids,0);
        rejected([&]{compact.authorize(&remap);});compact.terminal(&rows);compact.checked(0);compact.authorize(&remap);
        auto local=tensor(GGML_TYPE_I32,GGML_OP_RESHAPE,"path_local_ids-0",2,2);local.src[0]=&remap;expert.src[2]=&local;
        compact.authorize(&expert);compact.finish();require(compact.local_maps_authorized==1);rejected([&]{compact.authorize(&remap);});
        auto scaled=tensor(GGML_TYPE_F32,GGML_OP_SCALE,"ffn_moe_weights_scaled-0",1,2,2);scaled.src[0]=&rows;
        for (float scale : {1.25f,1.0000001f}) {
            post_router_guard s;s.configure(1,scale,false);s.begin();s.enqueue(&ids,0);
            float params[2]={scale,0};std::memcpy(scaled.op_params,params,sizeof(params));
            require(s.terminal(&rows)==-1);require(s.terminal(&scaled)==0);s.checked(0);s.finish();
            s.begin();s.enqueue(&ids,0);params[0]=1;std::memcpy(scaled.op_params,params,sizeof(params));rejected([&]{s.terminal(&scaled);});
        }
        post_router_guard invalid;rejected([&]{invalid.configure(1,NAN,false);});
        invalid.configure(1,0,false);invalid.begin();ids.type=GGML_TYPE_F32;rejected([&]{invalid.enqueue(&ids,0);});
        std::cout << "original pointer,terminal dependencies,pre-index/expert authorization,scale and epoch checks passed\n";
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n';return 1; }
}
