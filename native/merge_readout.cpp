// Merge a sparse fitted output LoRA using the pinned GGML weight codecs.
// stdout is a binary head tensor; the caller writes an atomic complete GGUF.
#include "ggml.h"
#include "gguf.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

struct file_model {
    size_t bytes;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta{nullptr, gguf_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{nullptr, ggml_free};
    std::ifstream file;
    file_model(const char * path, size_t limit): bytes(std::filesystem::file_size(path)), file(path, std::ios::binary) {
        if (bytes > limit || !file) throw std::runtime_error("input outside byte bound");
        ggml_context * raw = nullptr;
        meta.reset(gguf_init_from_file(path, {true, &raw})); tensors.reset(raw);
        if (!meta || !tensors) throw std::runtime_error("invalid GGUF input");
    }
    std::string text(const char * key) {
        auto id = gguf_find_key(meta.get(), key);
        if (id < 0 || gguf_get_kv_type(meta.get(), id) != GGUF_TYPE_STRING)
            throw std::runtime_error(std::string("missing string metadata: ")+key);
        return gguf_get_val_str(meta.get(), id);
    }
    ggml_tensor * tensor(const char * name) {
        auto * t = ggml_get_tensor(tensors.get(), name);
        if (!t || !ggml_is_contiguous(t)) throw std::runtime_error("missing contiguous tensor");
        auto start = offset(name), n = ggml_nbytes(t);
        if (start > bytes || n > bytes-start) throw std::runtime_error("tensor outside file");
        return t;
    }
    size_t offset(const char * name) {
        auto id = gguf_find_tensor(meta.get(), name);
        if (id < 0) throw std::runtime_error("unknown tensor");
        return gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), id);
    }
    void read(size_t start, void * destination, size_t n) {
        if (start > bytes || n > bytes-start) throw std::runtime_error("read outside file");
        file.seekg(start);
        if (!file.read(static_cast<char *>(destination), n)) throw std::runtime_error("truncated tensor");
    }
};

static void merge(const char * base_path, const char * adapter_path, const std::string & precision) {
    file_model base(base_path, 16ULL*1024*1024*1024), adapter(adapter_path, 32*1024*1024);
    auto arch = base.text("general.architecture");
    if (arch == "qwen2moe_path") arch = "qwen2moe";
    if (adapter.text("general.architecture") != arch || adapter.text("general.type") != "adapter" ||
        adapter.text("debugger.edit.method") != "constrained_readout_v1" || gguf_get_n_tensors(adapter.meta.get()) != 2)
        throw std::runtime_error("expected a compatible fitted sparse readout adapter");
    auto * head = base.tensor("output.weight");
    auto * a = adapter.tensor("output.weight.lora_a");
    auto * b = adapter.tensor("output.weight.lora_b");
    const int64_t width = head->ne[0], vocab = head->ne[1], rank = a->ne[1];
    auto alpha = gguf_find_key(adapter.meta.get(), "adapter.lora.alpha");
    if (width < 1 || width > 4096 || vocab < 1 || vocab > 1048576 || rank < 1 || rank > 32 ||
        head->ne[2] != 1 || head->ne[3] != 1 || a->ne[0] != width || a->ne[2] != 1 || a->ne[3] != 1 ||
        b->ne[0] != rank || b->ne[1] != vocab || b->ne[2] != 1 || b->ne[3] != 1 ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || ggml_nbytes(a)+ggml_nbytes(b) > 32*1024*1024 ||
        alpha < 0 || gguf_get_kv_type(adapter.meta.get(), alpha) != GGUF_TYPE_FLOAT32 ||
        gguf_get_val_f32(adapter.meta.get(), alpha) != rank)
        throw std::runtime_error("unsupported readout shape or scaling");
    // Only codecs exercised by this exporter; other formats need separate validation.
    if (head->type != GGML_TYPE_F32 && head->type != GGML_TYPE_F16 && head->type != GGML_TYPE_BF16 && head->type != GGML_TYPE_Q8_0)
        throw std::runtime_error("supported output head types: F32, F16, BF16, Q8_0");
    ggml_type output_type = head->type;
    if (precision == "f16") output_type = GGML_TYPE_F16;
    else if (precision == "f32") output_type = GGML_TYPE_F32;
    else if (precision != "same") throw std::runtime_error("precision must be same, f16 or f32");
    std::vector<float> wa(width*rank), wb(vocab*rank);
    adapter.read(adapter.offset(a->name), wa.data(), wa.size()*4);
    adapter.read(adapter.offset(b->name), wb.data(), wb.size()*4);
    for (auto * values : {&wa, &wb}) for (auto v : *values)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite adapter weights");
    std::vector<int64_t> active;
    for (int64_t token=0; token<vocab; token++) {
        bool changed = false;
        for (int64_t c=0; c<rank; c++) changed |= wb[token*rank+c] != 0;
        if (changed) active.push_back(token);
    }
    if (active.empty() || active.size() > size_t(rank)) throw std::runtime_error("expected sparse fitted readout rows");
    const size_t input_row = ggml_row_size(head->type, width), output_row = ggml_row_size(output_type, width);
    std::vector<char> raw(std::max(input_row, output_row));
    std::vector<float> row(width), restored(width);
    auto decode = [&](ggml_type type, float * values) {
        if (type == GGML_TYPE_F32) std::memcpy(values, raw.data(), width*4);
        else ggml_get_type_traits(type)->to_float(raw.data(), values, width);
    };
    double max_error = 0;
    size_t written = 0;
    const auto write = [&](const char * data, size_t size) {
        std::cout.write(data, size);
        if (!std::cout) throw std::runtime_error("head output failed");
        written += size;
    };
    const size_t start = base.offset(head->name);
    if (output_type == head->type) {
        // Byte-copy every untouched row, including its original quantization scales.
        std::vector<char> chunk(1024*1024);
        size_t position = 0;
        for (auto token : active) {
            const size_t end = token*input_row;
            while (position < end) {
                auto n = std::min(chunk.size(), end-position);
                base.read(start+position, chunk.data(), n); write(chunk.data(), n); position += n;
            }
            base.read(start+position, raw.data(), input_row); decode(head->type, row.data());
            for (int64_t d=0; d<width; d++) {
                double delta=0; for (int64_t c=0; c<rank; c++) delta += double(wb[token*rank+c])*wa[c*width+d];
                row[d] += delta;
                if (!std::isfinite(row[d])) throw std::runtime_error("nonfinite merged row");
            }
            if (ggml_quantize_chunk(output_type, row.data(), raw.data(), 0, 1, width, nullptr) != output_row)
                throw std::runtime_error("wrong quantization byte count");
            decode(output_type, restored.data());
            for (int64_t d=0; d<width; d++) {
                if (!std::isfinite(restored[d])) throw std::runtime_error("nonfinite encoded weight");
                max_error = std::max(max_error, std::abs(double(row[d])-restored[d]));
            }
            write(raw.data(), output_row); position += input_row;
        }
        while (position < ggml_nbytes(head)) {
            auto n = std::min(chunk.size(), ggml_nbytes(head)-position);
            base.read(start+position, chunk.data(), n); write(chunk.data(), n); position += n;
        }
    } else {
        for (int64_t token=0; token<vocab; token++) {
            base.read(start+token*input_row, raw.data(), input_row); decode(head->type, row.data());
            for (int64_t d=0; d<width; d++) {
                double delta=0; for (int64_t c=0; c<rank; c++) delta += double(wb[token*rank+c])*wa[c*width+d];
                row[d] += delta;
                if (!std::isfinite(row[d])) throw std::runtime_error("nonfinite merged row");
            }
            if (ggml_quantize_chunk(output_type, row.data(), raw.data(), 0, 1, width, nullptr) != output_row)
                throw std::runtime_error("wrong quantization byte count");
            decode(output_type, restored.data());
            for (int64_t d=0; d<width; d++) {
                if (!std::isfinite(restored[d])) throw std::runtime_error("nonfinite encoded weight");
                max_error = std::max(max_error, std::abs(double(row[d])-restored[d]));
            }
            write(raw.data(), output_row);
        }
    }
    std::cout.flush(); if (!std::cout) throw std::runtime_error("head flush failed");
    std::cerr << json({{"schema",1},{"llama_cpp_commit",GGUF_DEBUGGER_LLAMA_COMMIT},{"bytes",written},
        {"rank",rank},{"active_token_rows",active},{"output_type_id",output_type},
        {"max_abs_weight_rounding",max_error}}).dump() << '\n';
    ggml_quantize_free();
}

int main(int argc, char ** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: gguf-merge-readout BASE ADAPTER same|f16|f32 (binary stdout)");
        merge(argv[1],argv[2],argv[3]); return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
