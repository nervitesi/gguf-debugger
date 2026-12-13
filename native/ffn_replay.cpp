#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "json.hpp"
#include "weight_product_reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;
constexpr size_t limit = 128 * 1024 * 1024;

static std::vector<float> values(ggml_tensor * tensor) {
    if (!ggml_is_contiguous(tensor)) throw std::runtime_error("expected contiguous gradient operand");
    std::vector<float> result(ggml_nelements(tensor));
    std::vector<char> raw(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor,raw.data(),0,raw.size());
    if(tensor->type==GGML_TYPE_F32)std::memcpy(result.data(),raw.data(),raw.size());
    else {
        auto decode=ggml_get_type_traits(tensor->type)->to_float;
        if(!decode)throw std::runtime_error("no public dequantizer for gradient operand");
        decode(raw.data(),result.data(),result.size());
    }
    for(auto value:result)if(!std::isfinite(value))throw std::runtime_error("nonfinite gradient operand");
    return result;
}

static void replay(const char * path, const char * device, float gate_scale, const json & request) {
    const auto size = std::filesystem::file_size(path);
    if (size > limit) throw std::runtime_error("FFN bundle exceeds 128 MiB");
    ggml_context * raw = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> bundle(gguf_init_from_file(path, {true, &raw}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> directory(raw, ggml_free);
    if (!bundle || !directory || gguf_get_n_tensors(bundle.get()) > 64) throw std::runtime_error("invalid FFN bundle");
    const auto meta = [&](const char * key) {
        const auto id = gguf_find_key(bundle.get(), key);
        if (id < 0 || gguf_get_kv_type(bundle.get(), id) != GGUF_TYPE_STRING) throw std::runtime_error("missing FFN metadata");
        return std::string(gguf_get_val_str(bundle.get(), id));
    };
    if (meta("ffn_replay.schema") != "1") throw std::runtime_error("unsupported FFN schema");
    const float epsilon = std::stof(meta("ffn_replay.epsilon"));
    const auto originals = json::parse(meta("ffn_replay.original_expert_ids")).get<std::vector<int32_t>>();
    const auto observed = json::parse(meta("ffn_replay.observed_slot_ids")).get<std::vector<int32_t>>();
    if (!(epsilon > 0) || !std::isfinite(epsilon) || originals.empty() || originals.size() > 64 || observed.empty() || observed.size() > 64)
        throw std::runtime_error("invalid FFN configuration");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> operands(ggml_init({70 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!operands) throw std::runtime_error("could not allocate operands");
    size_t total = 0;
    std::vector<ggml_tensor *> stored;
    const auto require = [&](const std::string & name) {
        auto * tensor = ggml_get_tensor(directory.get(), name.c_str());
        if (!tensor || !ggml_is_contiguous(tensor)) throw std::runtime_error("invalid tensor: " + name);
        for (auto n : tensor->ne) if (n <= 0 || n > 32768) throw std::runtime_error("invalid tensor extent");
        const auto key = gguf_find_tensor(bundle.get(), name.c_str());
        const auto start = gguf_get_data_offset(bundle.get()) + gguf_get_tensor_offset(bundle.get(), key);
        const auto bytes = ggml_nbytes(tensor);
        if (start > size || bytes > size - start || bytes > limit - total) throw std::runtime_error("tensor outside byte limits");
        total += bytes;
        auto * result = ggml_dup_tensor(operands.get(), tensor);
        ggml_set_name(result, name.c_str());stored.push_back(result);
        return result;
    };
    auto * input = require("input");
    auto * norm_weight = require("ffn_norm");
    auto * router = require("ffn_gate_inp");
    auto * gate_weight = require("experts.gate");
    auto * up_weight = require("experts.up");
    auto * down_weight = require("experts.down");
    auto * shared_gate_weight = require("ffn_gate_shexp");
    auto * shared_up_weight = require("ffn_up_shexp");
    auto * shared_down_weight = require("ffn_down_shexp");
    auto * shared_router = require("ffn_gate_inp_shexp");
    const bool project=gguf_find_key(bundle.get(),"ffn_replay.output_token_ids")>=0;
    std::vector<int32_t> output_ids;
    ggml_tensor * output_norm=nullptr,* output_rows=nullptr;
    if(project) {
        auto ids=json::parse(meta("ffn_replay.output_token_ids"));
        auto vocab=json::parse(meta("ffn_replay.vocab_size"));
        if(!ids.is_array() || ids.empty() || ids.size()>32 || !vocab.is_number_integer() ||
           vocab.get<int64_t>()<1 || vocab.get<int64_t>()>1048576)throw std::runtime_error("invalid selected projection");
        std::set<int32_t> unique;
        for(const auto & id:ids) {
            if(!id.is_number_integer() || id.get<int64_t>()<0 || id.get<int64_t>()>=vocab.get<int64_t>() ||
               !unique.insert(id.get<int32_t>()).second)throw std::runtime_error("invalid output token ID");
            output_ids.push_back(id.get<int32_t>());
        }
        output_norm=require("output_norm");output_rows=require("output_rows");
    }
    std::map<std::string, ggml_tensor *> references;
    for (const char * name : {"ffn_norm", "ffn_moe_logits", "ffn_moe_probs", "ffn_moe_weights", "ffn_moe_gate", "ffn_moe_up",
                            "ffn_moe_swiglu", "ffn_moe_down", "ffn_moe_weighted", "ffn_moe_out", "ffn_gate", "ffn_up",
                            "ffn_swiglu", "ffn_shexp_gate_inp", "ffn_shexp_gate", "ffn_shexp", "ffn_shexp_out", "ffn_out"}) {
        references[name] = require(std::string("ref.") + name);
        if (references[name]->type != GGML_TYPE_F32) throw std::runtime_error("references must be F32");
    }
    if(project)for(const auto & name:{"l_out","result_norm","output_rows"}) {
        references[name]=require(std::string("ref.")+name);
        if(references[name]->type!=GGML_TYPE_F32)throw std::runtime_error("projection references must be F32");
    }
    const int64_t width = input->ne[0], count = observed.size(), hidden = gate_weight->ne[1], shared_hidden = shared_gate_weight->ne[1];
    bool record_products=false;
    if(request.contains("record_gate_products")) {
        if(!request.at("record_gate_products").is_boolean())throw std::runtime_error("record_gate_products must be boolean");
        record_products=request.at("record_gate_products").get<bool>();
        if(record_products && (width>8192 || hidden*count>16384))throw std::runtime_error("gate product recording exceeds component bounds");
    }
    const auto shape = [](ggml_tensor * tensor, int64_t a, int64_t b=1, int64_t c=1) {
        return tensor->ne[0] == a && tensor->ne[1] == b && tensor->ne[2] == c && tensor->ne[3] == 1;
    };
    if (input->type != GGML_TYPE_F32 || !shape(input,width) || !shape(norm_weight,width) || router->ne[0] != width ||
        !shape(router,width,router->ne[1]) || count > router->ne[1] ||
        !shape(gate_weight,width,hidden,originals.size()) || !shape(up_weight,width,hidden,originals.size()) ||
        !shape(down_weight,hidden,width,originals.size()) || !shape(shared_gate_weight,width,shared_hidden) ||
        !shape(shared_up_weight,width,shared_hidden) || !shape(shared_down_weight,shared_hidden,width) || !shape(shared_router,width))
        throw std::runtime_error("incompatible FFN weight shapes");
    if(project && (!shape(output_norm,width) || !shape(output_rows,width,output_ids.size())))
        throw std::runtime_error("incompatible selected projection shapes");
    std::map<int32_t,int32_t> remap;
    for (size_t i=0;i<originals.size();i++) {
        if (originals[i]<0 || originals[i]>=router->ne[1] || !remap.emplace(originals[i],i).second)
            throw std::runtime_error("invalid original expert map");
    }
    for (auto id : observed) if (!remap.count(id)) throw std::runtime_error("observed route outside expert map");
    std::set<int32_t> edit_ids;
    const bool selected=request.contains("expert_ids");
    if(selected) {
        const auto & ids=request.at("expert_ids");
        if(!ids.is_array() || ids.empty() || ids.size()>64)throw std::runtime_error("invalid selected expert IDs");
        for(const auto & id:ids) {
            if(!id.is_number_integer() || id.get<int64_t>()<0 || id.get<int64_t>()>=router->ne[1] ||
               !edit_ids.insert(id.get<int32_t>()).second)throw std::runtime_error("invalid selected expert ID");
        }
    }
    std::map<int32_t,std::vector<float>> deltas;
    if(request.contains("gate_deltas")) {
        const auto & edits=request.at("gate_deltas");size_t components=0;
        if(!edits.is_object() || edits.empty() || edits.size()>64)throw std::runtime_error("invalid gate deltas");
        for(auto it=edits.begin();it!=edits.end();++it) {
            if(it.key().empty() || it.key().find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid delta expert ID");
            int32_t id=std::stoi(it.key());
            if(id<0 || id>=router->ne[1] || deltas.count(id) || !it.value().is_array() || int64_t(it.value().size())!=hidden)
                throw std::runtime_error("delta requires one complete gate vector for an original expert ID");
            components+=it.value().size();if(components>16384)throw std::runtime_error("gate deltas exceed component bound");
            auto & vector=deltas[id];
            for(const auto & item:it.value()) {
                if(!item.is_number())throw std::runtime_error("invalid gate delta value");
                float value=item.get<float>();
                if(!std::isfinite(value) || std::abs(value)>16)throw std::runtime_error("gate delta must be finite and within +/-16");
                vector.push_back(value);
            }
        }
    }
    std::vector<std::pair<size_t,size_t>> pairs;
    if(request.contains("margin_pairs")) {
        const auto & requested=request.at("margin_pairs");
        if(!project || !requested.is_array() || requested.empty() || requested.size()>2 || hidden*count>16384 ||
           ggml_nelements(down_weight)>32*1024*1024)throw std::runtime_error("invalid or oversized gradient request");
        for(const auto & pair:requested) {
            if(!pair.is_array() || pair.size()!=2 || pair[0]==pair[1])throw std::runtime_error("gradient needs two distinct selected token IDs");
            std::vector<size_t> indices;
            for(const auto & token:pair) {
                if(!token.is_number_integer() || token.get<int64_t>()<0 || token.get<int64_t>()>1048576)
                    throw std::runtime_error("invalid margin token ID");
                auto found=std::find(output_ids.begin(),output_ids.end(),token.get<int32_t>());
                if(found==output_ids.end())throw std::runtime_error("margin token is absent from selected head rows");
                indices.push_back(found-output_ids.begin());
            }
            auto value=std::make_pair(indices[0],indices[1]);
            if(std::find(pairs.begin(),pairs.end(),value)!=pairs.end())throw std::runtime_error("duplicate margin pair");
            pairs.push_back(value);
        }
    }
    // These leaves receive outputs computed by the first graph, never reference values.
    auto * normalized = ggml_new_tensor_2d(operands.get(),GGML_TYPE_F32,width,1);
    auto * local_ids = ggml_new_tensor_2d(operands.get(),GGML_TYPE_I32,count,1);
    auto * route_weights = ggml_new_tensor_3d(operands.get(),GGML_TYPE_F32,1,count,1);
    auto * computed_ffn=project ? ggml_new_tensor_2d(operands.get(),GGML_TYPE_F32,width,1) : nullptr;
    auto * factors=ggml_new_tensor_3d(operands.get(),GGML_TYPE_F32,1,count,1);
    auto * additions=ggml_new_tensor_3d(operands.get(),GGML_TYPE_F32,hidden,count,1);

    ggml_backend_load_all();
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_init_by_name(device,nullptr),ggml_backend_free);
    if (!backend) throw std::runtime_error("requested backend unavailable");
    if (ggml_backend_is_cpu(backend.get())) ggml_backend_cpu_set_n_threads(backend.get(),4);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(operands.get(),backend.get()),ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("could not allocate FFN tensors");
    std::ifstream file(path,std::ios::binary);
    for (auto * tensor : stored) {
        const auto key = gguf_find_tensor(bundle.get(),tensor->name);
        const auto start = gguf_get_data_offset(bundle.get()) + gguf_get_tensor_offset(bundle.get(),key);
        std::vector<char> bytes(ggml_nbytes(tensor));file.seekg(start);
        if (!file.read(bytes.data(),bytes.size())) throw std::runtime_error("truncated FFN payload");
        ggml_backend_tensor_set(tensor,bytes.data(),0,bytes.size());
    }
    json comparisons=json::array();
    const auto compare = [&](const std::string & name, ggml_tensor * actual) {
        auto * expected=references.at(name);
        if (!ggml_are_same_shape(actual,expected) || actual->type!=GGML_TYPE_F32 || !ggml_is_contiguous(actual))
            throw std::runtime_error("incompatible stage reference: " + name);
        std::vector<float> a(ggml_nelements(actual)),b(a.size());
        ggml_backend_tensor_get(actual,a.data(),0,a.size()*4);ggml_backend_tensor_get(expected,b.data(),0,b.size()*4);
        double maximum=0,squared=0;size_t different=0;
        for(size_t i=0;i<a.size();i++) {
            const double delta=double(a[i])-b[i];
            if(!std::isfinite(delta))throw std::runtime_error("nonfinite stage comparison: " + name);
            maximum=std::max(maximum,std::abs(delta));squared+=delta*delta;different+=delta!=0;
        }
        comparisons.push_back({{"stage",name},{"elements",a.size()},{"different",different},
                               {"max_abs",maximum},{"rmse",std::sqrt(squared/a.size())}});
        return a;
    };
    const auto context = []() {
        auto * value=ggml_init({ggml_graph_overhead()+512*ggml_tensor_overhead(),nullptr,true});
        if(!value)throw std::runtime_error("could not allocate graph context");
        return std::unique_ptr<ggml_context,decltype(&ggml_free)>(value,ggml_free);
    };
    const auto execute = [&](ggml_context * ctx, const std::vector<ggml_tensor *> & outputs) {
        auto * graph=ggml_new_graph(ctx);
        for(auto * tensor:outputs){ggml_set_output(tensor);ggml_build_forward_expand(graph,tensor);}
        for(int i=0;i<ggml_graph_n_nodes(graph);i++) {
            if(!ggml_backend_supports_op(backend.get(),ggml_graph_node(graph,i)))throw std::runtime_error("unsupported FFN operation on backend");
        }
        std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> allocator(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())),ggml_gallocr_free);
        if(!allocator || !ggml_gallocr_alloc_graph(allocator.get(),graph) || ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("connected FFN computation failed");
        return allocator;
    };

    auto first=context();auto * ctx=first.get();
    auto * norm=ggml_mul(ctx,ggml_rms_norm(ctx,input,epsilon),norm_weight);
    auto * logits=ggml_mul_mat(ctx,router,norm);
    auto * probs=ggml_soft_max(ctx,logits);
    auto * ids=ggml_argsort_top_k(ctx,probs,count);
    auto * weights=ggml_get_rows(ctx,ggml_reshape_3d(ctx,probs,1,router->ne[1],1),ids);
    auto first_buffer=execute(ctx,{norm,logits,probs,ids,weights});
    const auto norm_values=compare("ffn_norm",norm);
    compare("ffn_moe_logits",logits);compare("ffn_moe_probs",probs);
    const auto weight_values=compare("ffn_moe_weights",weights);
    std::vector<int32_t> route(count),local(count);
    ggml_backend_tensor_get(ids,route.data(),0,route.size()*sizeof(int32_t));
    for(size_t i=0;i<route.size();i++) {
        if(!remap.count(route[i]))throw std::runtime_error("recomputed router requested an expert absent from this bundle: "+std::to_string(route[i]));
        local[i]=remap.at(route[i]);
    }
    ggml_backend_tensor_set(normalized,norm_values.data(),0,norm_values.size()*4);
    ggml_backend_tensor_set(local_ids,local.data(),0,local.size()*sizeof(int32_t));
    ggml_backend_tensor_set(route_weights,weight_values.data(),0,weight_values.size()*4);
    std::vector<float> factor_values(count,1),delta_values(hidden*count,0);
    std::set<int32_t> requested_ids=edit_ids,matched_ids,unreached_ids;
    for(const auto & edit:deltas)requested_ids.insert(edit.first);
    bool scale_applied=false,delta_applied=false;
    for(size_t slot=0;slot<route.size();slot++) {
        if(!selected || edit_ids.count(route[slot]))factor_values[slot]=gate_scale;
        scale_applied|=factor_values[slot]!=1;
        if(deltas.count(route[slot])) {
            const auto & delta=deltas.at(route[slot]);
            std::copy(delta.begin(),delta.end(),delta_values.begin()+slot*hidden);
            delta_applied|=std::any_of(delta.begin(),delta.end(),[](float value){return value!=0;});
        }
        if(requested_ids.count(route[slot]))matched_ids.insert(route[slot]);
    }
    for(auto id:requested_ids)if(!matched_ids.count(id))unreached_ids.insert(id);
    ggml_backend_tensor_set(factors,factor_values.data(),0,factor_values.size()*4);
    ggml_backend_tensor_set(additions,delta_values.data(),0,delta_values.size()*4);

    auto second=context();ctx=second.get();
    std::vector<std::pair<std::string,ggml_tensor *>> stages;
    const auto record=[&](const char * name,ggml_tensor * tensor){stages.emplace_back(name,tensor);return tensor;};
    auto * gate=ggml_mul_mat_id(ctx,gate_weight,normalized,local_ids);
    if(scale_applied)gate=selected ? ggml_mul(ctx,gate,factors) : ggml_scale(ctx,gate,gate_scale);
    if(delta_applied)gate=ggml_add(ctx,gate,additions);
    record("ffn_moe_gate",gate);
    auto * up=record("ffn_moe_up",ggml_mul_mat_id(ctx,up_weight,normalized,local_ids));
    auto * hidden_values=record("ffn_moe_swiglu",ggml_swiglu_split(ctx,gate,up));
    auto * down=record("ffn_moe_down",ggml_mul_mat_id(ctx,down_weight,hidden_values,local_ids));
    auto * weighted=record("ffn_moe_weighted",ggml_mul(ctx,down,route_weights));
    std::vector<ggml_tensor *> views;
    for(int64_t i=0;i<count;i++)views.push_back(ggml_view_2d(ctx,weighted,width,1,weighted->nb[2],i*weighted->nb[1]));
    auto * merged=views[0];for(int64_t i=1;i<count;i++)merged=ggml_add(ctx,merged,views[i]);
    if(count==1)merged=ggml_cont(ctx,merged);
    record("ffn_moe_out",merged);
    auto * shared_gate=record("ffn_gate",ggml_mul_mat(ctx,shared_gate_weight,normalized));
    auto * shared_up=record("ffn_up",ggml_mul_mat(ctx,shared_up_weight,normalized));
    auto * shared_hidden_values=record("ffn_swiglu",ggml_swiglu_split(ctx,shared_gate,shared_up));
    auto * shared=record("ffn_shexp",ggml_mul_mat(ctx,shared_down_weight,shared_hidden_values));
    auto * shared_logit=record("ffn_shexp_gate_inp",ggml_mul_mat(ctx,shared_router,normalized));
    // Match the pinned Qwen2MoE graph's sigmoid expression exactly.
    auto * shared_scale=record("ffn_shexp_gate",ggml_div(ctx,ggml_silu(ctx,shared_logit),shared_logit));
    auto * shared_out=record("ffn_shexp_out",ggml_mul(ctx,shared,shared_scale));
    record("ffn_out",ggml_add(ctx,merged,shared_out));
    std::vector<ggml_tensor *> outputs;for(auto & entry:stages)outputs.push_back(entry.second);
    auto second_buffer=execute(ctx,outputs);
    std::vector<float> output;
    for(auto & entry:stages)output=compare(entry.first,entry.second);
    json projection=nullptr,directions=json::array();
    if(project) {
        // This internal leaf receives the freshly computed FFN, never ref.ffn_out.
        ggml_backend_tensor_set(computed_ffn,output.data(),0,output.size()*sizeof(float));
        auto third=context();ctx=third.get();
        auto * residual=ggml_add(ctx,input,computed_ffn);
        auto * normalized_output=ggml_mul(ctx,ggml_rms_norm(ctx,residual,epsilon),output_norm);
        auto * scores=ggml_mul_mat(ctx,output_rows,normalized_output);
        auto third_buffer=execute(ctx,{residual,normalized_output,scores});
        auto z=compare("l_out",residual);compare("result_norm",normalized_output);
        auto actual_scores=compare("output_rows",scores);
        projection={{"token_ids",output_ids},{"logits",actual_scores},
                    {"scope","selected vocabulary rows only; full-model free generation must be tested separately"}};
        if(!pairs.empty()) {
            // Continuous surrogate through the decoded down/head weights. GGML's
            // activation quantization is not differentiated; finite differences
            // on the actual forward graph must validate any proposed step.
            auto gamma=values(output_norm),head=values(output_rows),down_values=values(down_weight);
            auto gates=values(gate),ups=values(up);
            double r2=epsilon;for(float value:z)r2+=double(value)*value/width;
            const double inv=1/std::sqrt(r2);
            for(auto pair:pairs) {
                std::vector<double> dz(width);double dot=0;
                for(int64_t d=0;d<width;d++) {
                    dz[d]=double(gamma[d])*(double(head[pair.first*width+d])-head[pair.second*width+d]);
                    dot+=dz[d]*z[d];
                }
                for(int64_t d=0;d<width;d++)dz[d]=(dz[d]-z[d]*dot/(width*r2))*inv;
                json experts=json::array();double squared=0;
                for(size_t slot=0;slot<route.size();slot++) {
                    std::vector<float> gradient(hidden);std::vector<double> back(hidden,0);double local_squared=0;
                    for(int64_t d=0;d<width;d++)for(int64_t h=0;h<hidden;h++)
                        back[h]+=dz[d]*down_values[(local[slot]*width+d)*hidden+h];
                    for(int64_t h=0;h<hidden;h++) {
                        const double g=gates[slot*hidden+h];
                        const double sig=g>=0 ? 1/(1+std::exp(-g)) : std::exp(g)/(1+std::exp(g));
                        double value=back[h]*weight_values[slot]*ups[slot*hidden+h]*sig*(1+g*(1-sig));
                        if(!std::isfinite(value))throw std::runtime_error("nonfinite margin gradient");
                        gradient[h]=float(value);local_squared+=value*value;
                    }
                    squared+=local_squared;
                    experts.push_back({{"expert_id",route[slot]},{"values",gradient},{"l2",std::sqrt(local_squared)}});
                }
                directions.push_back({{"target_token_id",output_ids[pair.first]},{"competitor_token_id",output_ids[pair.second]},
                    {"actual_margin",double(actual_scores[pair.first])-actual_scores[pair.second]},
                    {"l2",std::sqrt(squared)},{"experts",experts},
                    {"variable","additive routed gate outputs after scaling, before SwiGLU"},
                    {"method","continuous decoded-weight surrogate; validate against finite differences of the quantized forward graph"}});
            }
        }
    }
    json gate_products=nullptr;
    if(record_products) {
        const auto gates=values(gate);
        json experts=json::array(),reference={{"applicable",false},{"reason","CPU type-trait reference is not a Metal kernel input capture"}};
        for(size_t slot=0;slot<route.size();slot++)
            experts.push_back({{"expert_id",route[slot]},{"values",std::vector<float>(gates.begin()+slot*hidden,gates.begin()+(slot+1)*hidden)}});
        if(ggml_backend_is_cpu(backend.get()) && cpu_product_reference::supported(gate_weight->type)) {
            const cpu_product_reference cpu(gate_weight->type,norm_values);
            reference={{"applicable",true},{"input_type",ggml_type_name(cpu.input_type)},
                {"effective_input_values",cpu.effective_input},{"max_input_quantization_abs",cpu.max_input_error},
                {"method","Recomputed pinned CPU type-trait quantization, not a capture of private workspace"}};
        }
        gate_products={{"normalized_input",norm_values},{"experts",experts},{"cpu_reference",reference},
            {"scope","Actual recomputed gate outputs after local edits, before SwiGLU; reference activations are not inputs"}};
    }
    output.resize(std::min<size_t>(8,output.size()));
    std::cout<<json({{"backend",device},{"block",meta("ffn_replay.block")},{"epoch",meta("ffn_replay.epoch")},
        {"source_run",meta("ffn_replay.source_run")},{"scope",project ? "connected single-row final FFN and selected logits" : "connected single-row Qwen2MoE FFN"},
        {"external_activation_inputs",{"ffn_inp"}},{"router_recomputed",true},{"selected_expert_ids",route},
        {"observed_expert_ids",observed},{"same_route",route==observed},{"gate_scale",gate_scale},
        {"scale_expert_ids",selected ? json(edit_ids) : json(nullptr)},
        {"matched_expert_ids",matched_ids},{"unreached_expert_ids",unreached_ids},
        {"gate_delta_applied",delta_applied},{"margin_directions",directions},{"gate_products",gate_products},
        {"physical_buffer",ggml_backend_buffer_name(buffer.get())},
        {"phase",gguf_find_key(bundle.get(),"ffn_replay.phase")>=0 ? meta("ffn_replay.phase") : "decode"},
        {"projection",projection},
        {"stages",comparisons},{"output_samples",output}}).dump(2)<<'\n';
}

int main(int argc,char ** argv) {
    if(argc<3 || argc>6){std::cerr<<"Usage: gguf-ffn-replay BUNDLE.gguf BACKEND [GATE_SCALE] [--request FILE.json]\n";return 2;}
    try {
        float scale=1;int index=3;json request=json::object();
        if(index<argc && std::string(argv[index])!="--request") {
            size_t end=0;scale=std::stof(argv[index],&end);
            if(end!=std::strlen(argv[index]))throw std::runtime_error("invalid gate scale");++index;
        }
        if(index<argc) {
            if(std::string(argv[index])!="--request" || index+2!=argc || std::filesystem::file_size(argv[index+1])>1024*1024)
                throw std::runtime_error("invalid FFN request");
            std::ifstream input(argv[index+1]);input>>request;
            if(!request.is_object())throw std::runtime_error("FFN request must be an object");
            for(auto it=request.begin();it!=request.end();++it)if(it.key()!="expert_ids" && it.key()!="gate_deltas" && it.key()!="margin_pairs" && it.key()!="record_gate_products")
                throw std::runtime_error("unknown FFN request field");
        }
        if(!std::isfinite(scale) || scale<0 || scale>16)throw std::runtime_error("gate scale must be finite and between 0 and 16");
        replay(argv[1],argv[2],scale,request);return 0;
    }catch(const std::exception & error){std::cerr<<error.what()<<'\n';return 1;}
}
