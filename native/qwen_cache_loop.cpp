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

Graph and tensor loading adapted from models/qwen2.cpp at
171527522610996f5f0acf12334e185156ca8f44. Upstream files are unchanged.
*/
#include "qwen_cache_loop.h"
#include "models/models.h"
#include "gguf.h"
#include <algorithm>
#include <filesystem>
#include <stdexcept>

struct cache_model : llama_model_qwen2 {
    cache_loop_config config;
    std::vector<midloop_slot> schedule;
    int physical_layers = 0;
    cache_model(llama_model_params params, cache_loop_config value)
        : llama_model_qwen2(params), config(value) { arch = LLM_ARCH_QWEN2; }
    void load_arch_hparams(llama_model_loader & loader) override {
        llama_model_qwen2::load_arch_hparams(loader);
        physical_layers = hparams.n_layer();
        if (physical_layers != 24 || hparams.n_embd != 896 || hparams.n_expert != 0)
            throw std::runtime_error("midloop currently supports the 24-layer, width-896 dense Qwen only");
        schedule = cache_loop_storage(physical_layers, config);
        const auto original = hparams;
        for (size_t slot = 0; slot < schedule.size(); ++slot) {
            const int physical = schedule[slot].physical;
            hparams.n_head_arr[slot] = original.n_head_arr[physical];
            hparams.n_head_kv_arr[slot] = original.n_head_kv_arr[physical];
            hparams.n_ff_arr[slot] = original.n_ff_arr[physical];
            hparams.is_swa_impl[slot] = original.is_swa_impl[physical];
            hparams.is_recr_impl[slot] = original.is_recr_impl[physical];
        }
        hparams.n_layer_all = schedule.size();
    }
    void load_arch_tensors(llama_model_loader & loader) override {
        const auto logical_layers = hparams.n_layer_all;
        hparams.n_layer_all = physical_layers;
        llama_model_qwen2::load_arch_tensors(loader);
        hparams.n_layer_all = logical_layers;
        const std::vector<llama_layer> physical(layers.begin(), layers.begin() + physical_layers);
        for (size_t slot = 0; slot < schedule.size(); ++slot) layers[slot] = physical[schedule[slot].physical];
    }
    struct graph : llm_graph_context { graph(const llm_graph_params & params); };
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        if (config.loop.iterations == 1) return llama_model_qwen2::build_arch_graph(params);
        return std::make_unique<graph>(params);
    }
};

llama_model * load_qwen_cache_loop(const char * path, llama_model_params params, cache_loop_config config) {
    if (params.devices || params.kv_overrides || params.vocab_only || params.no_alloc ||
        params.split_mode == LLAMA_SPLIT_MODE_TENSOR ||
        (params.n_gpu_layers != 0 && params.n_gpu_layers != 99))
        throw std::runtime_error("midloop requires allocated CPU or single Metal execution");
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, path, splits, nullptr, params.load_mode,
        params.check_tensors, false, false, nullptr, params.tensor_buft_overrides);
    const int key = gguf_find_key(loader.metadata, "general.architecture");
    if (key < 0 || gguf_get_kv_type(loader.metadata, key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(loader.metadata, key)) != "qwen2" || !splits.empty())
        throw std::runtime_error("midloop requires a single dense Qwen2 GGUF");
    loader.lazy.mode = params.lazy_mode;
    auto model = std::make_unique<cache_model>(params, config);
    if (params.n_gpu_layers > 0) {
        ggml_backend_dev_t selected = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto device = ggml_backend_dev_get(i);
            if (std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device))) == "MTL") {
                selected = device;
                break;
            }
        }
        if (!selected) throw std::runtime_error("Metal device unavailable");
        model->devices.push_back({false, selected});
    }
    model->t_start_us = ggml_time_us();
    model->load_hparams(loader);
    model->load_vocab(loader);
    model->load_stats(loader);
    if (!model->load_tensors(loader)) throw std::runtime_error("midloop model loading cancelled");
    model->t_load_us = ggml_time_us() - model->t_start_us;
    return model.release();
}


cache_model::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & wrapper = static_cast<const cache_model &>(model);
    const auto & cfg = wrapper.config.loop;
    const bool separate = wrapper.config.policy == "separate";
    auto * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv();
    auto * out_ids = build_inp_out_ids();
    auto * hidden = build_inp_embd(model.tok_embd);
    const int width = cfg.last - cfg.first + 1;
    int visit = 0;
    auto layer = [&](ggml_tensor * input, int physical, int storage) -> ggml_tensor * {
        const int call = visit++;
        auto * residual = input;
        auto * cur = build_norm(input, model.layers[storage].attn_norm, nullptr, LLM_NORM_RMS, storage);
        auto [q, k, v] = build_qkv(model.layers[storage], cur,
            hparams.n_embd_head_v(), n_head, n_head_kv, storage);
        q = build_rope(q, inp_pos, storage);
        k = build_rope(k, inp_pos, storage);
        if (physical >= cfg.first && physical <= cfg.last) {
            // Observe the actual unquantized projections before cache conversion.
            auto * kc = ggml_cont_2d(ctx0, k, 128, n_tokens);
            auto * vc = ggml_cont_2d(ctx0, v, 128, n_tokens);
            cb(kc, "cache_kcur", call);
            cb(vc, "cache_vcur", call);
            ggml_build_forward_expand(gf, kc);
            ggml_build_forward_expand(gf, vc);
        }
        cur = build_attn(inp_attn, model.layers[storage].wo, model.layers[storage].wo_b,
            model.layers[storage].wo_s, q, k, v, nullptr, nullptr, nullptr,
            1.0f / sqrtf(float(hparams.n_embd_head_v())), storage);
        if (physical == 23 && out_ids) {
            cur = ggml_get_rows(ctx0, cur, out_ids);
            residual = ggml_get_rows(ctx0, residual, out_ids);
        }
        auto * ffn_input = ggml_add(ctx0, cur, residual);
        cur = build_norm(ffn_input, model.layers[storage].ffn_norm, nullptr, LLM_NORM_RMS, storage);
        cur = build_ffn(cur, model.layers[storage].ffn_up, nullptr, model.layers[storage].ffn_up_s,
            model.layers[storage].ffn_gate, nullptr, model.layers[storage].ffn_gate_s,
            model.layers[storage].ffn_down, nullptr, model.layers[storage].ffn_down_s,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, storage);
        return build_cvec(ggml_add(ctx0, cur, ffn_input), storage);
    };
    for (int physical = 0; physical < cfg.first; ++physical) hidden = layer(hidden, physical, physical);
    auto * initial = hidden;
    ggml_tensor * natural = nullptr;
    for (int iteration = 0; iteration < cfg.iterations; ++iteration) {
        auto * before = ggml_dup(ctx0, hidden);
        cb(before, "variant_input", iteration);
        auto * raw = before;
        for (int physical = cfg.first; physical <= cfg.last; ++physical) {
            const int storage = separate ? physical + iteration * width : physical;
            raw = layer(raw, physical, storage);
        }
        cb(raw, "variant_raw", iteration);
        if (iteration == 0) natural = raw;
        auto * mixed = cfg.mixing == 1.0f ? ggml_dup(ctx0, raw) :
            ggml_add(ctx0, before, ggml_scale(ctx0, ggml_sub(ctx0, raw, before), cfg.mixing));
        cb(mixed, "variant_mixed", iteration);
        hidden = mixed;
        if (iteration == cfg.iterations - 1 && cfg.anchor != 0) {
            hidden = cfg.anchor == 1 ? ggml_add(ctx0, natural, ggml_scale(ctx0, mixed, 0)) :
                ggml_add(ctx0, ggml_scale(ctx0, natural, cfg.anchor), ggml_scale(ctx0, mixed, 1-cfg.anchor));
        } else hidden = ggml_dup(ctx0, hidden);
        cb(hidden, "variant_output", iteration);
    }
    if (!separate) {
        // Body writes overwrite only the current batch positions. Their past
        // remains canonical; a final stash replaces every provisional current KV.
        // The zero dependency orders cache=first after the entire loop body.
        auto * stash = wrapper.config.policy == "canonical_first" ?
            ggml_add(ctx0, initial, ggml_scale(ctx0, hidden, 0)) : ggml_dup(ctx0, hidden);
        cb(stash, "stash_input", -1);
        for (int physical = cfg.first; physical <= cfg.last; ++physical) stash = layer(stash, physical, physical);
        cb(stash, "stash_output", -1);
        ggml_build_forward_expand(gf, stash);
        hidden = ggml_add(ctx0, hidden, ggml_scale(ctx0, stash, 0));
    }
    for (int physical = cfg.last + 1; physical < 24; ++physical) {
        const int storage = separate ? physical + width * (cfg.iterations-1) : physical;
        hidden = layer(hidden, physical, storage);
    }
    auto * normalized = build_norm(hidden, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(normalized, "result_norm", -1);
    res->t_embd = normalized;
    auto * logits = build_lora_mm(model.output, normalized, model.output_s);
    if (model.output_b) logits = ggml_add(ctx0, logits, model.output_b);
    cb(logits, "result_output", -1);
    res->t_logits = logits;
}
