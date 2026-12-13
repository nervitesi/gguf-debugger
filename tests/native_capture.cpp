#include "tensor_capture.h"
#include "ggml-alloc.h"

#include <array>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

template<class T, size_t N>
static void verify_prefix(const ggml_tensor * tensor, const std::array<T, N> & expected) {
    std::array<T, N> observed{};
    if (scalar_width(tensor->type) != sizeof(T) ||
        read_logical_prefix(tensor, reinterpret_cast<uint8_t *>(observed.data()), N, sizeof(T)) != N ||
        observed != expected) {
        throw std::runtime_error("captured tensor differs from expected logical values");
    }
}

static void verify_capture(const char * device) {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name(device, nullptr), ggml_backend_free);
    if (!backend) throw std::runtime_error("backend unavailable");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({16 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!context) throw std::runtime_error("context allocation failed");
    auto * matrix = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 3, 2);
    auto * transpose = ggml_transpose(context.get(), matrix);
    auto * view = ggml_view_2d(context.get(), matrix, 2, 2, matrix->nb[1], sizeof(float));
    auto * wide = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 2048, 2);
    auto * wide_transpose = ggml_transpose(context.get(), wide);
    auto * bf16 = ggml_new_tensor_1d(context.get(), GGML_TYPE_BF16, 3);
    auto * i32 = ggml_new_tensor_1d(context.get(), GGML_TYPE_I32, 2);
    auto * i64 = ggml_new_tensor_1d(context.get(), GGML_TYPE_I64, 3);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(context.get(), backend.get()), ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("tensor allocation failed");

    const std::array<float, 6> physical{1, 2, 3, 4, 5, 6};
    ggml_backend_tensor_set(matrix, physical.data(), 0, sizeof(physical));
    verify_prefix(transpose, std::array<float, 5>{1, 4, 2, 5, 3});
    verify_prefix(view, std::array<float, 4>{2, 3, 5, 6});

    std::array<float, 4096> wide_values{};
    for (size_t index = 0; index < wide_values.size(); ++index) wide_values[index] = index;
    ggml_backend_tensor_set(wide, wide_values.data(), 0, sizeof(wide_values));
    std::array<float, 1025> capped{};
    if (read_logical_prefix(wide_transpose, reinterpret_cast<uint8_t *>(capped.data()), capped.size(), sizeof(float)) != 1024 ||
        capped[1022] != 511 || capped[1023] != 2559 || capped[1024] != 0) {
        throw std::runtime_error("strided read did not respect the backend call limit");
    }

    const std::array<uint16_t, 3> bf16_bits{0x3f80, 0xc020, 0x7fc0};
    const std::array<int32_t, 2> i32_values{INT32_MIN, INT32_MAX};
    const std::array<int64_t, 3> i64_values{INT64_MIN, (int64_t{1} << 53) + 1, INT64_MAX};
    ggml_backend_tensor_set(bf16, bf16_bits.data(), 0, sizeof(bf16_bits));
    ggml_backend_tensor_set(i32, i32_values.data(), 0, sizeof(i32_values));
    ggml_backend_tensor_set(i64, i64_values.data(), 0, sizeof(i64_values));
    verify_prefix(bf16, bf16_bits);
    verify_prefix(i32, i32_values);
    verify_prefix(i64, i64_values);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    try {
        verify_capture(argv[1]);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
