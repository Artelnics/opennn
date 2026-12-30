// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/tensor_types.h"
#include "opennn/core/string_utilities.h"

#include <algorithm>

namespace opennn
{

#ifdef OPENNN_HAS_CUDA

CudnnDescriptor<cudnnTensorDescriptor_t> TensorView::get_descriptor() const
{
    int batch_count = 1, channels = 1, height = 1, width = 1;
    const size_t rank = shape.get_rank();
    if (rank >= 1) channels    = static_cast<int>(shape[rank - 1]);
    if (rank >= 2) batch_count = static_cast<int>(shape[0]);
    if (rank >= 3) width       = static_cast<int>(shape[rank - 2]);
    if (rank >= 4) height      = static_cast<int>(shape[rank - 3]);

    CudnnDescriptor<cudnnTensorDescriptor_t> descriptor;
    if (batch_count <= 0 || channels <= 0 || height <= 0 || width <= 0)
        return descriptor;

    throw_if(Index(batch_count) * channels * height * width > Index(numeric_limits<int>::max()),
             "TensorView descriptor: {}x{}x{}x{} exceeds the cuDNN 4d descriptor limit of INT32_MAX elements.",
             batch_count, channels, height, width);

    CHECK_CUDNN(descriptor.create());
    CHECK_CUDNN(cudnnSetTensor4dDescriptor(descriptor, CUDNN_TENSOR_NHWC,
                                           to_cudnn(type),
                                           batch_count, channels, height, width));
    return descriptor;
}

static void fill_cuda(const TensorView& view, float value)
{
    if (value == 0.0f)
        return device::set_zero(view.get_data(), view.byte_size(), Device::CUDA);

    CHECK_CUDNN(cudnnSetTensor(device::get_cudnn_handle(),
                               view.get_descriptor(), view.get_data(), &value));
}

#else

CudnnDescriptor<cudnnTensorDescriptor_t> TensorView::get_descriptor() const OPENNN_CUDA_STUB_BODY(TensorView::get_descriptor)

static void fill_cuda(const TensorView&, float)
{
    throw_cuda_required("TensorView::fill on a CUDA tensor");
}

#endif

void TensorView::fill(float value) const
{
    if (!data) return;

    if (is_cuda())
        return fill_cuda(*this, value);

    if (value == 0.0f)
    {
        memset(data, 0, size_t(byte_size()));
        return;
    }

    throw_if(type != Type::FP32,
             "TensorView::fill: a non-zero fill requires FP32 storage.");

    float* values = static_cast<float*>(data);
    std::fill(values, values + size(), value);
}

string shape_to_string(const Shape& shape)
{
    ostringstream buffer;

    throw_if(shape.empty(),
             "Dimensions size must be greater than 0.\n");

    for (size_t i = 0; i < shape.get_rank(); ++i)
        buffer << shape[i] << ' ';

    return buffer.str();
}

Shape string_to_shape(const string& text)
{
    Shape result;

    throw_if(text.empty(),
             "Input string must not be empty.\n");

    for (const Index value : parse_number_list<Index>(text, "Shape", ' '))
        result.push_back(value);

    return result;
}

void fill_tensor_data(const MatrixR& matrix,
                      const vector<Index>& row_indices,
                      const vector<Index>& column_indices,
                      const span<float> tensor_span,
                      ColumnContiguity column_contiguity)
{
    const Index rows_number = row_indices.size();
    const Index columns_number = column_indices.size();

    if (rows_number == 0 || columns_number == 0) return;

    throw_if(ssize(tensor_span) < rows_number * columns_number,
             "fill_tensor_data: output buffer holds {} values but {}x{} = {} are required.",
             ssize(tensor_span), rows_number, columns_number, rows_number * columns_number);

    float* __restrict tensor_data = tensor_span.data();

    const float* matrix_data = matrix.data();

    const Index matrix_cols_number = matrix.cols();

    const bool parallel_fill = rows_number * columns_number >= 65536;
    if (columns_number == 1 && !parallel_fill)
    {
        const Index column = column_indices.front();
        for (Index i = 0; i < rows_number; ++i)
            tensor_data[i] = matrix(row_indices[i], column);
        return;
    }

    if (resolve_column_contiguity(column_contiguity, column_indices))
    {
        const Index first = column_indices.front();
        const size_t bytes = size_t(columns_number) * sizeof(float);
        #pragma omp parallel for schedule(static) if(parallel_fill)
        for (Index i = 0; i < rows_number; ++i)
            memcpy(tensor_data + i * columns_number, &matrix(row_indices[i], first), bytes);
        return;
    }

    #pragma omp parallel for schedule(static) if(parallel_fill)
    for (Index i = 0; i < rows_number; ++i)
    {
        const float* source = matrix_data + row_indices[i] * matrix_cols_number;
        float* destination = tensor_data + i * columns_number;
        for (Index j = 0; j < columns_number; ++j)
            destination[j] = source[column_indices[j]];
    }
}

void copy_device_to_host_float(const void* device_src, Type src_dtype,
                               Index element_count, float* host_dst,
                               DeviceStream stream,
                               vector<uint16_t>& bf16_staging)
{
    if (element_count == 0) return;

    throw_if(src_dtype != Type::FP32 && src_dtype != Type::BF16,
             "copy_device_to_host_float: unsupported dtype.");
    const Index bytes = detail::checked_index_multiply(element_count, type_bytes(src_dtype),
                                                       "copy_device_to_host_float");
    void* destination = host_dst;
    if (src_dtype == Type::BF16)
    {
        bf16_staging.resize(size_t(element_count));
        destination = bf16_staging.data();
    }

    device::copy_async(destination, device_src, bytes, device::CopyKind::DeviceToHost, stream);
    device::synchronize(stream);
    if (src_dtype == Type::BF16)
        ranges::transform(bf16_staging, host_dst, bfloat16_to_float_host);
}

void copy_device_to_host_float(const void* device_src, Type src_dtype,
                               Index element_count, float* host_dst,
                               DeviceStream stream)
{
    vector<uint16_t> bf16_staging;
    copy_device_to_host_float(device_src, src_dtype, element_count,
                              host_dst, stream, bf16_staging);
}

}
