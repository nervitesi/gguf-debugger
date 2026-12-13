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
#include "qwen_loop_variants.h"
#include "models/models.h"
#include "gguf.h"
#include <algorithm>
#include <filesystem>
#include <stdexcept>

struct variant_model : llama_model_qwen2 {
    loop_variant_config config;
    std::vector<midloop_slot> schedule;
    int physical_layers = 0;
    variant_model(llama_model_params params, loop_variant_config value)
        : llama_model_qwen2(params), config(value) { arch = LLM_ARCH_QWEN2; }
    void load_arch_hparams(llama_model_loader & loader) override {
        llama_model_qwen2::load_arch_hparams(loader);
        physical_layers = hparams.n_layer();
        if (physical_layers != 24 || hparams.n_embd != 896 || hparams.n_expert != 0)
            throw std::runtime_error("midloop currently supports the 24-layer, width-896 dense Qwen only");
        schedule = loop_variant_schedule(physical_layers, config);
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
        if (config.iterations == 1) return llama_model_qwen2::build_arch_graph(params);
        return std::make_unique<graph>(params);
    }
};

llama_model * load_qwen_loop_variant(const char * path, llama_model_params params, loop_variant_config config) {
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
    auto model = std::make_unique<variant_model>(params, config);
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

variant_model::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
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

    const auto & loop = static_cast<const variant_model &>(model);
    ggml_tensor * pass_input = nullptr;
    ggml_tensor * previous_input = nullptr;
    ggml_tensor * natural = nullptr;
    for (int il = 0; il < n_layer; ++il) {
        const auto & slot = loop.schedule.at(il);
        const bool inside = slot.physical >= loop.config.first && slot.physical <= loop.config.last;
        const bool group_start = inside && (loop.config.mode == "layer" || slot.physical == loop.config.first);
        const bool group_end = inside && (loop.config.mode == "layer" || slot.physical == loop.config.last);
        if (group_start) {
            if (slot.iteration == 0) {
                previous_input = nullptr;
                natural = nullptr;
            }
            pass_input = ggml_dup(ctx0, inpL);
            cb(pass_input, "variant_input", il);
            inpL = pass_input;
        }
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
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

        // feed-forward network
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
        if (group_end) {
            cb(cur, "variant_raw", il);
            if (slot.iteration == 0) natural = cur;
            float mixing = loop.config.sham && slot.iteration > 0 ? 0.0f : loop.config.mixing;
            if (mixing != 1.0f) {
                cur = ggml_add(ctx0, pass_input,
                    ggml_scale(ctx0, ggml_sub(ctx0, cur, pass_input), mixing));
            } else {
                cur = ggml_dup(ctx0, cur);
            }
            if (previous_input && loop.config.momentum != 0.0f) {
                cur = ggml_add(ctx0, cur, ggml_scale(ctx0,
                    ggml_sub(ctx0, pass_input, previous_input), loop.config.momentum));
            }
            cb(cur, "variant_mixed", il);
            if (slot.iteration == loop.config.iterations - 1 && loop.config.anchor != 0.0f) {
                if (loop.config.anchor == 1.0f) {
                    cur = ggml_add(ctx0, natural, ggml_scale(ctx0, cur, 0.0f));
                } else {
                    cur = ggml_add(ctx0, ggml_scale(ctx0, natural, loop.config.anchor),
                        ggml_scale(ctx0, cur, 1.0f - loop.config.anchor));
                }
            } else {
                cur = ggml_dup(ctx0, cur);
            }
            cb(cur, "variant_output", il);
            previous_input = pass_input;
            inpL = cur;
        }
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    if (model.output_b != nullptr) {
        cur = ggml_add(ctx0, cur, model.output_b);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
