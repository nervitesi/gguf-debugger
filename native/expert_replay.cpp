#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;
constexpr size_t byte_limit = 64 * 1024 * 1024;

static void replay(const char * path, const char * device, const std::string & index) {
    const auto size = std::filesystem::file_size(path);
    if (size > (index.empty() ? byte_limit : 2ull * 1024 * 1024 * 1024)) {
        throw std::runtime_error("expert bundle exceeds its byte limit");
    }
    if (index.find_first_not_of("0123456789") != std::string::npos || index.size() > 9) {
        throw std::runtime_error("invalid trace index");
    }
    const std::string prefix = index.empty() ? "" : "op." + index + ".";
    ggml_context * tensors_raw = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> bundle(
        gguf_init_from_file(path, {true, &tensors_raw}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(tensors_raw, ggml_free);
    if (!bundle || !tensors || gguf_get_n_tensors(bundle.get()) > 1024 ||
        (index.empty() && gguf_get_n_tensors(bundle.get()) != 4)) throw std::runtime_error("invalid expert bundle");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> operands(
        ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!operands) throw std::runtime_error("could not allocate operands");
    size_t total_bytes = 0;

    const auto require = [&](const char * name) {
        const auto full_name = prefix + name;
        auto * tensor = ggml_get_tensor(tensors.get(), full_name.c_str());
        if (!tensor || !ggml_is_contiguous(tensor)) throw std::runtime_error(std::string("invalid tensor: ") + name);
        for (auto dimension : tensor->ne) {
            if (dimension <= 0 || dimension > 32768) throw std::runtime_error("invalid tensor extent");
        }
        const auto key = gguf_find_tensor(bundle.get(), full_name.c_str());
        const auto start = gguf_get_data_offset(bundle.get()) + gguf_get_tensor_offset(bundle.get(), key);
        if (start > size || ggml_nbytes(tensor) > size - start) throw std::runtime_error("tensor outside bundle");
        total_bytes += ggml_nbytes(tensor);
        if (total_bytes > byte_limit) throw std::runtime_error("operation exceeds 64 MiB");
        auto * result = ggml_dup_tensor(operands.get(), tensor);
        ggml_set_name(result, full_name.c_str());
        return result;
    };
    auto * weights = require("experts");
    auto * activation = require("activation");
    auto * ids = require("routing_ids");
    auto * reference = require("reference");
    if (activation->type != GGML_TYPE_F32 || reference->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        weights->ne[3] != 1 || activation->ne[0] != weights->ne[0] ||
        activation->ne[2] != 1 || activation->ne[3] != 1 ||
        ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->ne[0] % activation->ne[1] != 0 ||
        reference->ne[0] != weights->ne[1] || reference->ne[1] != ids->ne[0] ||
        reference->ne[2] != 1 || reference->ne[3] != 1) {
        throw std::runtime_error("incompatible replay tensor shapes or types");
    }

    ggml_backend_load_all();
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name(device, nullptr), ggml_backend_free);
    if (!backend) throw std::runtime_error("requested backend is unavailable");
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> input_buffer(
        ggml_backend_alloc_ctx_tensors(operands.get(), backend.get()), ggml_backend_buffer_free);
    if (!input_buffer) throw std::runtime_error("could not allocate input tensors");

    std::ifstream input(path, std::ios::binary);
    const auto load = [&](ggml_tensor * tensor) {
        const auto index = gguf_find_tensor(bundle.get(), tensor->name);
        const auto start = gguf_get_data_offset(bundle.get()) + gguf_get_tensor_offset(bundle.get(), index);
        std::vector<char> data(ggml_nbytes(tensor));
        input.seekg(start);
        if (!input.read(data.data(), data.size())) throw std::runtime_error("could not read tensor bytes");
        ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
    };
    for (auto * tensor : {weights, activation, ids, reference}) load(tensor);
    std::vector<int32_t> route(ids->ne[0]);
    ggml_backend_tensor_get(ids, route.data(), 0, route.size() * sizeof(int32_t));
    for (auto index : route) {
        if (index < 0 || index >= weights->ne[2]) throw std::runtime_error("routing ID is outside exported matrices");
    }

    std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_context(
        ggml_init({ggml_graph_overhead() + 4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!graph_context) throw std::runtime_error("could not allocate graph");
    auto * result = ggml_mul_mat_id(graph_context.get(), weights, activation, ids);
    if (!ggml_backend_supports_op(backend.get(), result)) throw std::runtime_error("operation unsupported on backend");
    auto * graph = ggml_new_graph(graph_context.get());
    ggml_build_forward_expand(graph, result);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), ggml_gallocr_free);
    if (!allocator || !ggml_gallocr_alloc_graph(allocator.get(), graph) ||
        ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("expert replay failed");
    }

    std::vector<float> actual(ggml_nelements(result)), expected(actual.size());
    ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
    ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
    double maximum = 0, squared = 0;
    size_t different = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double delta = double(actual[i]) - expected[i];
        if (!std::isfinite(delta)) throw std::runtime_error("nonfinite comparison");
        different += delta != 0;
        maximum = std::max(maximum, std::abs(delta));
        squared += delta * delta;
    }
    std::cout << json({{"backend", device}, {"elements", actual.size()}, {"different", different},
                       {"max_abs", maximum}, {"rmse", std::sqrt(squared / actual.size())}}).dump(2) << '\n';
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: gguf-expert-replay BUNDLE.gguf BACKEND [TRACE_INDEX]\n";
        return 2;
    }
    try {
        replay(argv[1], argv[2], argc == 4 ? argv[3] : "");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
