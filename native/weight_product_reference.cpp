// Read only bounded recorded operands. No model loading or inference context.
#include "weight_product_reference.h"
#include "json.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using json = nlohmann::json;
constexpr size_t reference_limit = 65536;

static uint64_t integer(const json & value) {
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0))
        throw std::runtime_error("expected a nonnegative integer");
    return value.get<uint64_t>();
}

static std::vector<uint8_t> read(const json & storage, size_t expected) {
    const auto path = storage.at("file").get<std::string>();
    const auto offset = integer(storage.at("offset_bytes"));
    const auto bytes = integer(storage.at("bytes"));
    const auto size = std::filesystem::file_size(path);
    if (bytes != expected || offset > size || bytes > size-offset)
        throw std::runtime_error("recorded operand is outside its bounded file range");
    std::vector<uint8_t> result(bytes);
    std::ifstream input(path, std::ios::binary);
    input.seekg(offset);
    if (!input.read(reinterpret_cast<char *>(result.data()), bytes))
        throw std::runtime_error("incomplete recorded operand");
    return result;
}

int main() {
    try {
        const uint32_t endian = 1;
        if (!*reinterpret_cast<const uint8_t *>(&endian))
            throw std::runtime_error("recorded reference currently requires a little-endian host");
        std::vector<char> text(reference_limit+1);
        std::cin.read(text.data(), text.size());
        if (size_t(std::cin.gcount()) > reference_limit) throw std::runtime_error("request exceeds 64 KiB");
        const auto request = json::parse(text.data(), text.data()+std::cin.gcount());
        const auto width = integer(request.at("width"));
        const auto column = integer(request.at("column_start"));
        const auto count = integer(request.at("column_count"));
        if (width < 1 || width > 8192 || column >= width || count < 1 || count > 128 || count > width-column)
            throw std::runtime_error("invalid bounded reference dimensions");
        ggml_type type = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i)
            if (cpu_product_reference::supported(ggml_type(i)) && request.at("weight_type") == ggml_type_name(ggml_type(i)))
                type = ggml_type(i);
        if (type == GGML_TYPE_COUNT || width % ggml_blck_size(type))
            throw std::runtime_error("unsupported canonical weight type or width");
        const auto & rows = request.at("weights");
        const auto row_bytes = ggml_row_size(type, width);
        if (!rows.is_array() || rows.empty() || rows.size() > 4 ||
                width*4+rows.size()*row_bytes+cpu_product_reference::encoded_bytes(type,width) > reference_limit)
            throw std::runtime_error("recorded reference exceeds its 64 KiB operand budget");
        ggml_cpu_init();
        const auto raw_input = read(request.at("input"), width*4);
        std::vector<float> input(width), decoded(width);
        std::memcpy(input.data(), raw_input.data(), raw_input.size());
        const cpu_product_reference reference(type, input);
        std::string hex;
        for (auto byte : reference.encoded) {
            hex += "0123456789abcdef"[byte >> 4]; hex += "0123456789abcdef"[byte & 15];
        }
        json result = {{"input_type",ggml_type_name(reference.input_type)},
            {"encoded_input_hex",hex},{"max_input_quantization_abs",reference.max_input_error},
            {"effective_input_values",std::vector<float>(reference.effective_input.begin()+column,reference.effective_input.begin()+column+count)},
            {"rows",json::array()},{"scope","Recomputed pinned CPU type-trait reference from recorded canonical operands; no inference or private workspace capture."}};
        for (const auto & row : rows) {
            const auto weights = read(row,row_bytes);
            if (type == GGML_TYPE_F32) std::memcpy(decoded.data(),weights.data(),row_bytes);
            else ggml_get_type_traits(type)->to_float(weights.data(),decoded.data(),width);
            double original_dot = 0, effective_dot = 0;
            for (size_t i = 0; i < width; ++i) {
                if (!std::isfinite(decoded[i])) throw std::runtime_error("nonfinite recorded weight");
                original_dot += double(decoded[i])*input[i];
                effective_dot += double(decoded[i])*reference.effective_input[i];
            }
            result["rows"].push_back({{"cpu_vec_dot",reference.dot(weights.data())},
                {"decoded_f32_dot",original_dot},{"effective_input_f32_dot",effective_dot}});
        }
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
