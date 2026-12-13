/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Graph and tensor loading adapted from models/qwen2moe.cpp at
171527522610996f5f0acf12334e185156ca8f44. Upstream files are unchanged.
*/
#include "compact_model.h"
#include "models/models.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "path_guard.h"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

struct compact_path_model : llama_model_qwen2moe {
    std::vector<std::vector<int32_t>> expert_ids;
    bool compact_layout = true;
    int gate_key_block = -1;
    bool rectify_key = false;
    struct map_storage {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    };
    std::vector<std::unique_ptr<map_storage>> map_buffers;
    std::vector<ggml_tensor *> maps;
    std::unique_ptr<map_storage> key_storage;
    ggml_tensor * key_a = nullptr;
    ggml_tensor * key_b = nullptr;
    compact_path_model(const llama_model_params & params, std::vector<std::vector<int32_t>> ids)
        : llama_model_qwen2moe(params), expert_ids(std::move(ids)) { arch = LLM_ARCH_QWEN2MOE; }
    void load_arch_tensors(llama_model_loader &) override;
    void load_maps();
    struct graph : llm_graph_context {
        graph(const llm_graph_params & params);
        ggml_tensor * compact_moe(ggml_tensor * cur, int il) const;
    };
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        return std::make_unique<graph>(params);
    }
};

void compact_path_model::load_maps() {
    std::map<ggml_backend_buffer_type_t, std::vector<size_t>> groups;
    maps.resize(expert_ids.size());
    for (size_t il = 0; il < expert_ids.size(); ++il) groups[select_buft(il)].push_back(il);
    for (const auto & group : groups) {
        auto storage = std::make_unique<map_storage>();
        storage->ctx.reset(ggml_init({(group.second.size()+1)*ggml_tensor_overhead(), nullptr, true}));
        if (!storage->ctx) throw std::runtime_error("could not allocate compact ID maps");
        for (const auto il : group.second) {
            maps[il] = ggml_new_tensor_2d(storage->ctx.get(), GGML_TYPE_I32, 1, hparams.n_expert);
            ggml_format_name(maps[il], "path_expert_map-%zu", il);
        }
        storage->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(storage->ctx.get(), group.first));
        if (!storage->buffer) throw std::runtime_error("could not allocate compact ID map buffer");
        ggml_backend_buffer_set_usage(storage->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        map_buffers.push_back(std::move(storage));
    }
    for (size_t il = 0; il < maps.size(); ++il) {
        std::vector<int32_t> table(hparams.n_expert, -1);
        for (size_t local = 0; local < expert_ids[il].size(); ++local) table[expert_ids[il][local]] = int32_t(local);
        ggml_backend_tensor_set(maps[il], table.data(), 0, table.size()*sizeof(int32_t));
    }
}

llama_model * load_gate_key_model(const char * path, llama_model_params params,
        const char * adapter, const char * base_identity, std::string & activation) {
    namespace fs = std::filesystem;
    if (params.kv_overrides || params.devices || params.split_mode == LLAMA_SPLIT_MODE_TENSOR ||
            params.no_alloc || params.vocab_only || fs::file_size(path) > 16ULL*1024*1024*1024 ||
            fs::file_size(adapter) > 32ULL*1024*1024)
        throw std::runtime_error("gate-key loader requires an allocated single-device base <=16 GiB and adapter <=32 MiB");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(adapter, {true, nullptr}), gguf_free);
    if (!header || gguf_get_n_tensors(header.get()) != 2)
        throw std::runtime_error("gate-key adapter must contain exactly two matrices");
    const auto text = [&](const char * key) {
        const auto index = gguf_find_key(header.get(), key);
        if (index < 0 || gguf_get_kv_type(header.get(), index) != GGUF_TYPE_STRING)
            throw std::runtime_error(std::string("missing gate-key metadata ")+key);
        const char * value = gguf_get_val_str(header.get(), index);
        if (std::strlen(value) > 128*1024) throw std::runtime_error("gate-key metadata exceeds 128 KiB");
        return std::string(value);
    };
    if (text("general.architecture") != "qwen2moe" || text("general.type") != "adapter" ||
            text("adapter.type") != "gate_key" || text("debugger.gate_key.schema") != "1" ||
            text("debugger.edit.method") != "rank_one_original_expert_gate_key_v1")
        throw std::runtime_error("--gate-key requires an explicit original-ID gate_key adapter");
    activation = text("debugger.gate_key.activation");
    if (activation != "linear" && activation != "relu") throw std::runtime_error("unsupported gate-key activation");
    const auto hash = text("debugger.edit.source_sha256");
    if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid gate-key source SHA256");
    auto identity = nlohmann::json::parse(base_identity);
    identity.erase("path");
    if (identity != nlohmann::json::parse(text("debugger.gate_key.source_identity")))
        throw std::runtime_error("gate-key source identity changed; re-export against the verified base");
    auto selected = nlohmann::json::parse(text("debugger.edit.original_expert_ids"));
    if (!selected.is_array() || selected.empty() || selected.size() > 64)
        throw std::runtime_error("invalid gate-key original expert IDs");
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, path, splits, nullptr, params.load_mode,
        params.check_tensors, false, false, nullptr, params.tensor_buft_overrides);
    const int arch_index = gguf_find_key(loader.metadata, "general.architecture");
    if (arch_index < 0 || gguf_get_kv_type(loader.metadata, arch_index) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(loader.metadata, arch_index)) != "qwen2moe" ||
            !splits.empty() || gguf_find_key(loader.metadata, "split.count") >= 0)
        throw std::runtime_error("gate-key loader requires one full original-layout Qwen2MoE GGUF");
    loader.lazy.mode = params.lazy_mode;
    auto model = std::make_unique<compact_path_model>(params, std::vector<std::vector<int32_t>>{});
    model->compact_layout = false;
    if (params.n_gpu_layers > 0) {
        ggml_backend_dev_t device = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto current = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(current);
            if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                    std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(current))) == "MTL") {
                device = current; break;
            }
        }
        if (!device) throw std::runtime_error("gate-key GPU execution requires an available Metal device");
        model->devices.push_back({false, device});
    }
    model->t_start_us = ggml_time_us();
    model->load_hparams(loader); model->load_vocab(loader); model->load_stats(loader);
    const auto & hp = model->hparams;
    const int block = hp.n_layer()-1;
    const int64_t width = hp.n_embd, count = hp.n_expert;
    const int64_t used = hp.n_expert_used(block);
    const int64_t hidden = hp.n_ff_exp(block) ? hp.n_ff_exp(block) : hp.n_ff(block)/std::max<int64_t>(1, used);
    if (block < 0 || width < 1 || width > 4096 || hidden < 1 || hidden > 8192 ||
            count < 1 || count > 64 || used < 1 || used > count ||
            hp.n_expert_groups > 1 || std::any_of(hp.swiglu_clamp_exp.begin(), hp.swiglu_clamp_exp.end(),
                [](float x) { return x > 1e-6f; }))
        throw std::runtime_error("unsupported gate-key model dimensions or grouped/clamped routing");
    std::set<int> ids;
    for (const auto & item : selected) {
        if (!item.is_number_integer() || item.get<int64_t>() < 0 || item.get<int64_t>() >= count ||
                !ids.insert(item.get<int>()).second)
            throw std::runtime_error("invalid or duplicate original gate-key expert ID");
    }
    std::vector<float> values[2];
    std::string names[2];
    for (int part = 0; part < 2; ++part) {
        names[part] = "blk."+std::to_string(block)+".ffn_gate_exps.key_"+(part == 0 ? "a" : "b");
        const int index = gguf_find_tensor(header.get(), names[part].c_str());
        const int64_t shape[3] = {part == 0 ? width : 1, part == 0 ? 1 : hidden, count};
        if (index < 0 || gguf_get_tensor_type(header.get(), index) != GGML_TYPE_F32 ||
                gguf_get_tensor_ne(header.get(), index)[3] != 1)
            throw std::runtime_error("gate-key matrices must be named final-block rank-one F32 tensors");
        for (int axis = 0; axis < 3; ++axis) if (gguf_get_tensor_ne(header.get(), index)[axis] != shape[axis])
            throw std::runtime_error("gate-key matrix shape or original expert count mismatch");
        const uint64_t offset = gguf_get_data_offset(header.get())+gguf_get_tensor_offset(header.get(), index);
        const size_t per_expert = part == 0 ? width : hidden;
        const size_t bytes = per_expert*count*sizeof(float);
        if (offset > fs::file_size(adapter) || bytes > fs::file_size(adapter)-offset)
            throw std::runtime_error("truncated gate-key matrix");
        values[part].resize(per_expert*count);
        std::ifstream input(adapter, std::ios::binary); input.seekg(offset);
        input.read(reinterpret_cast<char *>(values[part].data()), bytes);
        if (!input) throw std::runtime_error("could not read complete gate-key matrix");
        for (size_t i = 0; i < values[part].size(); ++i) {
            const auto v = values[part][i];
            if (!std::isfinite(v) || std::fabs(v) > 16 || (!ids.count(i/per_expert) && v != 0))
                throw std::runtime_error("nonfinite, oversized or unselected nonzero gate-key weights");
        }
    }
    if (!model->load_tensors(loader)) throw std::runtime_error("gate-key base load cancelled");
    auto storage = std::make_unique<compact_path_model::map_storage>();
    storage->ctx.reset(ggml_init({4*ggml_tensor_overhead(), nullptr, true}));
    if (!storage->ctx) throw std::runtime_error("could not allocate gate-key metadata");
    model->key_a = ggml_new_tensor_3d(storage->ctx.get(), GGML_TYPE_F32, width, 1, count);
    model->key_b = ggml_new_tensor_3d(storage->ctx.get(), GGML_TYPE_F32, 1, hidden, count);
    ggml_set_name(model->key_a, names[0].c_str()); ggml_set_name(model->key_b, names[1].c_str());
    storage->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(storage->ctx.get(), model->select_buft(block)));
    if (!storage->buffer) throw std::runtime_error("could not allocate gate-key weights");
    ggml_backend_buffer_set_usage(storage->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(model->key_a, values[0].data(), 0, values[0].size()*sizeof(float));
    ggml_backend_tensor_set(model->key_b, values[1].data(), 0, values[1].size()*sizeof(float));
    model->key_storage = std::move(storage); model->gate_key_block = block; model->rectify_key = activation == "relu";
    model->t_load_us = ggml_time_us()-model->t_start_us;
    return model.release();
}

ggml_tensor * compact_path_model::graph::compact_moe(ggml_tensor * cur, int il) const {
    const auto & compact = static_cast<const compact_path_model &>(model);
    const auto & layer = model.layers[il];
    const int64_t tokens = cur->ne[1];
    auto * logits = build_lora_mm(layer.ffn_gate_inp, cur);
    cb(logits, "ffn_moe_logits", il);
    auto * probs = ggml_soft_max(ctx0, logits);
    cb(probs, "ffn_moe_probs", il);
    auto * global = ggml_argsort_top_k(ctx0, probs, n_expert_used);
    cb(global->src[0], "ffn_moe_argsort", il);
    // The mandatory callback validates these ORIGINAL IDs before downstream ops.
    cb(global, "ffn_moe_topk", il);
    auto * weights = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_expert, tokens), global);
    cb(weights, "ffn_moe_weights", il);
    if (hparams.expert_weights_scale != 0.0f && hparams.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, hparams.expert_weights_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }
    ggml_build_forward_expand(gf, weights);
    ggml_build_forward_expand(gf, cur);
    auto * local = global;
    if (compact.compact_layout) {
        // Broadcast the immutable ID table across tokens without repeated tables.
        auto * table = compact.maps.at(il);
        auto * broadcast = ggml_view_3d(ctx0, table, 1, n_expert, tokens, table->nb[1], 0, 0);
        local = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, broadcast, global), n_expert_used, tokens);
        cb(local, "path_local_ids", il);
    }
    auto * input = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, tokens);
    auto * up = build_lora_mm_id(layer.ffn_up_exps, input, local);
    cb(up, "ffn_moe_up", il);
    auto * gate = build_lora_mm_id(layer.ffn_gate_exps, input, local);
    if (il == compact.gate_key_block) {
        cb(gate, "ffn_moe_gate_base", il);
        auto * key = ggml_mul_mat_id(ctx0, compact.key_a, input, global);
        cb(key, "ffn_gate_key_linear", il);
        key = compact.rectify_key ? ggml_relu(ctx0, key) : ggml_scale(ctx0, key, 1.0f);
        cb(key, "ffn_gate_key_active", il);
        auto * delta = ggml_mul_mat_id(ctx0, compact.key_b, key, global);
        // Match the stock rank-one alpha=1 LoRA operation in the linear control.
        delta = ggml_scale(ctx0, delta, 1.0f);
        cb(delta, "ffn_gate_key_delta", il);
        gate = ggml_add(ctx0, gate, delta);
    }
    cb(gate, "ffn_moe_gate", il);
    auto * activated = ggml_swiglu_split(ctx0, gate, up);
    cb(activated, "ffn_moe_swiglu", il);
    auto * experts = build_lora_mm_id(layer.ffn_down_exps, activated, local);
    cb(experts, "ffn_moe_down", il);
    experts = ggml_mul(ctx0, experts, weights);
    cb(experts, "ffn_moe_weighted", il);
    ggml_build_forward_expand(gf, experts);
    std::vector<ggml_tensor *> slots;
    for (int i = 0; i < n_expert_used; ++i) {
        slots.push_back(ggml_view_2d(ctx0, experts, cur->ne[0], tokens, experts->nb[2], i*experts->nb[1]));
        ggml_build_forward_expand(gf, slots.back());
    }
    auto * out = slots.at(0);
    for (size_t i = 1; i < slots.size(); ++i) {
        out = ggml_add(ctx0, out, slots[i]);
        ggml_build_forward_expand(gf, out);
    }
    if (slots.size() == 1) out = ggml_cont(ctx0, out);
    cb(out, "ffn_moe_out", il);
    return out;
}

llama_model * load_compact_path_model(const char * path, llama_model_params params) {
    if (std::filesystem::file_size(path) > 16ULL*1024*1024*1024)
        throw std::runtime_error("compact model exceeds 16 GiB");
    llama_model_kv_override overrides[2]{};
    std::strcpy(overrides[0].key, "general.architecture");
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::strcpy(overrides[0].val_str, "qwen2moe");
    if (params.kv_overrides || params.devices || params.split_mode == LLAMA_SPLIT_MODE_TENSOR || params.no_alloc)
        throw std::runtime_error("compact loader supports the tracer's single-device allocated configuration only");
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, path, splits, nullptr, params.load_mode,
        params.check_tensors, false, false, overrides, params.tensor_buft_overrides);
    auto * header = loader.metadata;
    const auto text = [&](const char * key) {
        const auto index = gguf_find_key(header, key);
        if (index < 0 || gguf_get_kv_type(header, index) != GGUF_TYPE_STRING)
            throw std::runtime_error(std::string("missing compact metadata ")+key);
        const auto size = gguf_get_val_str(header, index);
        if (std::strlen(size) > 1024*1024) throw std::runtime_error("compact metadata exceeds 1 MiB");
        return std::string(size);
    };
    if (text("general.architecture") != "qwen2moe_path" || text("debugger.path.runtime") != "compact" ||
        text("debugger.path.schema") != "1" || text("debugger.path.original_architecture") != "qwen2moe")
        throw std::runtime_error("--compact-path requires a compact Qwen2MoE path model");
    auto ids = nlohmann::json::parse(text("debugger.path.experts"));
    if (!splits.empty() || gguf_find_key(header, "split.count") >= 0)
        throw std::runtime_error("compact split models are not supported");
    loader.lazy.mode = params.lazy_mode;
    // Validate dimensions before constructing the model or indexing per-block lists.
    uint32_t layers = 0, experts = 0, used = 0;
    loader.get_key(LLM_KV_BLOCK_COUNT, layers);
    loader.get_key(LLM_KV_EXPERT_COUNT, experts);
    loader.get_key(LLM_KV_EXPERT_USED_COUNT, used);
    path_guard validation;
    validation.configure(ids, layers, experts, used);
    auto mapping = ids.get<std::vector<std::vector<int32_t>>>();
    for (const auto & row : mapping) if (!std::is_sorted(row.begin(), row.end()))
        throw std::runtime_error("compact expert IDs must be sorted");
    auto model = std::make_unique<compact_path_model>(params, std::move(mapping));
    if (params.n_gpu_layers > 0) {
        ggml_backend_dev_t device = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * current = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(current);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                if (std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(current))) != "MTL") continue;
                device = current; break;
            }
        }
        if (!device) throw std::runtime_error("compact GPU execution requires an available Metal device");
        model->devices.push_back({false, device});
    }
    model->t_start_us = ggml_time_us();
    model->hparams.vocab_only = params.vocab_only;
    model->load_hparams(loader);
    model->load_vocab(loader);
    model->load_stats(loader);
    model->gguf_kv["general.architecture"] = "qwen2moe"; // effective graph architecture; source remains recorded
    if (params.vocab_only) return model.release();
    if (model->hparams.n_expert_groups > 1 || std::any_of(model->hparams.swiglu_clamp_exp.begin(),
            model->hparams.swiglu_clamp_exp.end(), [](float x) { return x > 1e-6f; }))
        throw std::runtime_error("compact loader does not implement grouped routing or clamped expert SwiGLU");
    if (!model->load_tensors(loader)) throw std::runtime_error("compact model load cancelled");
    model->load_maps();
    model->t_load_us = ggml_time_us()-model->t_start_us;
    return model.release();
}

void compact_path_model::load_arch_tensors(llama_model_loader & loader) {
    if (!compact_layout) {
        llama_model_qwen2moe::load_arch_tensors(loader);
        return;
    }
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);

        if (n_expert == 0) {
            throw std::runtime_error("n_expert must be > 0 for QWEN2MOE");
        }
        if (n_expert_used == 0) {
            throw std::runtime_error("n_expert_used must be > 0 for QWEN2MOE");
        }

        // MoE branch
        const int64_t n_ff_exp = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, int64_t(expert_ids.at(i).size())}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, int64_t(expert_ids.at(i).size())}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, int64_t(expert_ids.at(i).size())}, 0);

        // Shared expert branch
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", i), {n_embd}, 0);
        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {    n_embd, n_ff_shexp}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp,     n_embd}, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {    n_embd, n_ff_shexp}, 0);
    }
}

compact_path_model::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // MoE branch
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const auto & extension = static_cast<const compact_path_model &>(model);
        ggml_tensor * moe_out = extension.compact_layout || il == extension.gate_key_block ? compact_moe(cur, il) :
            build_moe_ffn(cur, model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps, model.layers[il].ffn_down_exps,
                nullptr, n_expert, n_expert_used, LLM_FFN_SILU, false,
                hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il);
        cb(moe_out, "ffn_moe_out", il);

        // FFN shared expert
        {
            ggml_tensor * cur_gate_inp = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
            cb(cur_gate_inp, "ffn_shexp_gate_inp", il);

            // sigmoid
            ggml_tensor * cur_gate = ggml_div(ctx0, ggml_silu(ctx0, cur_gate_inp), cur_gate_inp);
            cb(cur_gate, "ffn_shexp_gate", il);

            ggml_tensor * cur_ffn = build_ffn(cur,
                    model.layers[il].ffn_up_shexp,   NULL, NULL,
                    model.layers[il].ffn_gate_shexp, NULL, NULL,
                    model.layers[il].ffn_down_shexp, NULL, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur_ffn, "ffn_shexp", il);

            ggml_tensor * ffn_shexp_out = ggml_mul(ctx0, cur_ffn, cur_gate);
            cb(ffn_shexp_out, "ffn_shexp_out", il);

            moe_out = ggml_add(ctx0, moe_out, ffn_shexp_out);
            cb(moe_out, "ffn_out", il);

            cur = moe_out;
        }
        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
