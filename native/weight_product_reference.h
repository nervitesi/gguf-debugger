#pragma once

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// A recomputation through the pinned CPU type traits, not a capture of private
// workspace and not a claim that every optimized backend uses this exact path.
struct cpu_product_reference {
    ggml_type weight_type, input_type;
    std::vector<uint8_t> encoded;
    std::vector<float> effective_input;
    double max_input_error = 0;

    static bool supported(ggml_type type) {
        switch (type) {
            case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
            case GGML_TYPE_Q4_0: case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q3_K: case GGML_TYPE_Q6_K: return true;
            default: return false;
        }
    }
    static size_t encoded_bytes(ggml_type type, int64_t width) {
        if (!supported(type) || width < 1 || width > 8192)
            throw std::runtime_error("unsupported bounded CPU product reference");
        auto input = ggml_get_type_traits_cpu(type)->vec_dot_type;
        if (width % ggml_blck_size(input))
            throw std::runtime_error("CPU reference width is not quantization-block aligned");
        return ggml_row_size(input, width);
    }
    cpu_product_reference(ggml_type type, const std::vector<float> & input)
        : weight_type(type), input_type(GGML_TYPE_F32) {
        const auto bytes = encoded_bytes(type, input.size());
        const auto * weight_traits = ggml_get_type_traits_cpu(type);
        input_type = weight_traits->vec_dot_type;
        const auto * input_traits = ggml_get_type_traits_cpu(input_type);
        const auto * decode = ggml_get_type_traits(input_type);
        if (!weight_traits->vec_dot || !input_traits->from_float ||
                (input_type != GGML_TYPE_F32 && input_type != GGML_TYPE_Q8_K && !decode->to_float))
            throw std::runtime_error("CPU product traits are unavailable");
        if (std::any_of(input.begin(), input.end(), [](float v) { return !std::isfinite(v); }))
            throw std::runtime_error("nonfinite CPU product input");
        if (input_type == GGML_TYPE_Q8_K || input_type == GGML_TYPE_Q8_0) {
            const size_t block_size = ggml_blck_size(input_type);
            for (size_t start = 0; start < input.size(); start += block_size) {
                float maximum = 0;
                for (size_t i = start; i < start+block_size; ++i)
                    maximum = std::max(maximum,std::abs(input[i]));
                const float scale = maximum/127.f;
                const float inverse = input_type == GGML_TYPE_Q8_K ?
                    (maximum ? 127.f/maximum : 0.f) : (scale ? 1.f/scale : 0.f);
                if (!std::isfinite(inverse))
                    throw std::runtime_error("CPU input quantization exceeds the verified finite range");
            }
        }
        encoded.resize(bytes, 0);
        effective_input.resize(input.size());
        input_traits->from_float(input.data(), encoded.data(), input.size());
        if (input_type == GGML_TYPE_F32)
            std::memcpy(effective_input.data(), encoded.data(), bytes);
        else if (input_type == GGML_TYPE_Q8_K) {
            // The pinned generic table omits this internal format's decoder.
            // Canonical block_q8_K is float d, 256 int8 codes, 16 int16 sums.
            if (ggml_blck_size(input_type) != 256 || ggml_type_size(input_type) != 292)
                throw std::runtime_error("unexpected canonical Q8_K layout");
            for (size_t block = 0; block < input.size()/256; ++block) {
                float scale;
                std::memcpy(&scale,encoded.data()+block*292,sizeof(scale));
                for (size_t lane = 0; lane < 256; ++lane) {
                    int8_t code;
                    std::memcpy(&code,encoded.data()+block*292+4+lane,sizeof(code));
                    effective_input[block*256+lane] = scale*code;
                }
            }
        }
        else decode->to_float(encoded.data(), effective_input.data(), input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            if (!std::isfinite(effective_input[i]))
                throw std::runtime_error("nonfinite quantized CPU reference input");
            max_input_error = std::max(max_input_error, std::abs(double(input[i]) - effective_input[i]));
        }
    }
    float dot(const void * canonical_weight_row) const {
        float value = 0;
        ggml_get_type_traits_cpu(weight_type)->vec_dot(
            effective_input.size(), &value, 0, canonical_weight_row, 0, encoded.data(), 0, 1);
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite CPU reference product");
        return value;
    }
};
