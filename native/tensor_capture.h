#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

inline size_t scalar_width(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
            return ggml_type_size(type);
        default:
            return 0;
    }
}

template<class T>
T read_scalar(const uint8_t * bytes) {
    T value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

// Pack values in GGML logical order, with axis zero varying fastest. Bound
// the number of backend calls as well as the bytes copied for strided views.
inline size_t read_logical_prefix(const ggml_tensor * tensor, uint8_t * out, size_t count, size_t width) {
    if (ggml_is_contiguous(tensor)) {
        ggml_backend_tensor_get(tensor, out, 0, count * width);
        return count;
    }
    constexpr size_t max_reads = 1024;
    const size_t columns = tensor->ne[0];
    size_t copied = 0;
    for (size_t reads = 0; reads < max_reads && copied < count; ++reads) {
        const size_t column = copied % columns;
        size_t offset = column * tensor->nb[0];
        size_t row = copied / columns;
        for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
            offset += (row % tensor->ne[axis]) * tensor->nb[axis];
            row /= tensor->ne[axis];
        }
        const size_t span = tensor->nb[0] == width ? std::min(columns - column, count - copied) : 1;
        ggml_backend_tensor_get(tensor, out + copied * width, offset, span * width);
        copied += span;
    }
    return copied;
}
