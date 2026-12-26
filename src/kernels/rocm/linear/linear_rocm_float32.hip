#include <kernels/rocm/linear/linear_rocm_float32.hiph>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace kl
{

    namespace
    {

        constexpr int block_size = 16;
        constexpr int feature_tile_size = 32;
        constexpr int lds_bank_count = 32;

        void check_hip(
            const hipError_t error,
            const char *message)
        {
            if (error != hipSuccess)
            {
                throw std::runtime_error(
                    std::string(message) + ": " +
                    hipGetErrorString(error));
            }
        }

        constexpr unsigned int divide_up(
            const std::uint32_t value,
            const std::uint32_t divisor)
        {
            return value / divisor +
                   (value % divisor != 0U);
        }

        template <int outputs_per_thread, bool has_bias>
        __global__ void linear_rocm_float32_kernel(
            const float *__restrict__ input,
            const float *__restrict__ weights,
            const float *__restrict__ bias,
            float *__restrict__ result,
            const std::uint32_t batch_size,
            const std::uint32_t input_features,
            const std::uint32_t output_features)
        {
            constexpr int output_tile_size =
                block_size * outputs_per_thread;

            __shared__ float input_tile
                [output_tile_size]
                [feature_tile_size];

            __shared__ float weight_tile
                [output_tile_size]
                [feature_tile_size + 1];

            const int thread_x =
                static_cast<int>(threadIdx.x);

            const int thread_y =
                static_cast<int>(threadIdx.y);

            const std::uint32_t batch_start =
                blockIdx.y * output_tile_size;

            const std::uint32_t output_start =
                blockIdx.x * output_tile_size;

            float sums
                [outputs_per_thread]
                [outputs_per_thread] = {};

            for (std::uint32_t feature_base = 0;
                 feature_base < input_features;
                 feature_base += feature_tile_size)
            {
#pragma unroll
                for (int i = 0;
                     i < outputs_per_thread;
                     ++i)
                {
                    const int tile_row =
                        thread_y + i * block_size;

                    const std::uint32_t batch =
                        batch_start + tile_row;

                    const std::uint32_t output =
                        output_start + tile_row;

#pragma unroll
                    for (int offset = 0;
                         offset < feature_tile_size;
                         offset += block_size)
                    {
                        const int tile_feature =
                            thread_x + offset;

                        const std::uint32_t feature =
                            feature_base + tile_feature;

                        const bool valid_feature =
                            feature < input_features;

                        input_tile[tile_row][tile_feature] =
                            batch < batch_size && valid_feature
                                ? input[
                                      static_cast<std::size_t>(batch) *
                                          input_features +
                                      feature]
                                : 0.0F;

                        weight_tile[tile_row][tile_feature] =
                            output < output_features && valid_feature
                                ? weights[
                                      static_cast<std::size_t>(output) *
                                          input_features +
                                      feature]
                                : 0.0F;
                    }
                }

                __syncthreads();

#pragma unroll
                for (int k = 0;
                     k < feature_tile_size;
                     ++k)
                {
                    float input_values[outputs_per_thread];
                    float weight_values[outputs_per_thread];

#pragma unroll
                    for (int i = 0;
                         i < outputs_per_thread;
                         ++i)
                    {
                        input_values[i] =
                            input_tile
                                [thread_y + i * block_size]
                                [k];

                        weight_values[i] =
                            weight_tile
                                [thread_x + i * block_size]
                                [k];
                    }

#pragma unroll
                    for (int row = 0;
                         row < outputs_per_thread;
                         ++row)
                    {
#pragma unroll
                        for (int col = 0;
                             col < outputs_per_thread;
                             ++col)
                        {
                            sums[row][col] = fmaf(
                                input_values[row],
                                weight_values[col],
                                sums[row][col]);
                        }
                    }
                }

                __syncthreads();
            }

#pragma unroll
            for (int col = 0;
                 col < outputs_per_thread;
                 ++col)
            {
                const std::uint32_t output =
                    output_start +
                    thread_x +
                    col * block_size;

                if (output < output_features)
                {
                    float bias_value = 0.0F;

                    if constexpr (has_bias)
                    {
                        bias_value = bias[output];
                    }

#pragma unroll
                    for (int row = 0;
                         row < outputs_per_thread;
                         ++row)
                    {
                        const std::uint32_t batch =
                            batch_start +
                            thread_y +
                            row * block_size;

                        if (batch < batch_size)
                        {
                            float value =
                                sums[row][col];

                            if constexpr (has_bias)
                            {
                                value += bias_value;
                            }

                            result[
                                static_cast<std::size_t>(batch) *
                                    output_features +
                                output] = value;
                        }
                    }
                }
            }
        }

        template <int outputs_per_thread>
        void launch_linear_kernel(
            const float *input,
            const float *weights,
            const float *bias,
            float *result,
            const std::uint32_t batch_size,
            const std::uint32_t input_features,
            const std::uint32_t output_features)
        {
            constexpr int output_tile_size =
                block_size * outputs_per_thread;

            const dim3 block(
                block_size,
                block_size);

            const dim3 grid(
                divide_up(
                    output_features,
                    output_tile_size),
                divide_up(
                    batch_size,
                    output_tile_size));

            if (bias != nullptr)
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(
                        linear_rocm_float32_kernel<
                            outputs_per_thread,
                            true>),
                    grid,
                    block,
                    0,
                    0,
                    input,
                    weights,
                    bias,
                    result,
                    batch_size,
                    input_features,
                    output_features);
            }
            else
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(
                        linear_rocm_float32_kernel<
                            outputs_per_thread,
                            false>),
                    grid,
                    block,
                    0,
                    0,
                    input,
                    weights,
                    nullptr,
                    result,
                    batch_size,
                    input_features,
                    output_features);
            }
        }

        template <int output_tile_size, int features_per_tile>
        __device__ __forceinline__ int shared_row_index(
            const int feature,
            const int row)
        {
            constexpr int bank_rows =
                output_tile_size < lds_bank_count
                    ? output_tile_size
                    : lds_bank_count;
            constexpr int rows_per_group =
                bank_rows * 4 / features_per_tile;

            return row ^
                   ((feature / 4) * rows_per_group);
        }

        template <
            int output_tile_size,
            int features_per_tile,
            int threads,
            bool vectorized_io>
        __device__ __forceinline__ void load_swizzled_tile(
            const float *matrix,
            const std::uint32_t first_row,
            const std::uint32_t row_count,
            const std::uint32_t input_features,
            const std::uint32_t feature_base,
            const int tile_thread,
            float (&tile)
                [features_per_tile]
                [output_tile_size])
        {
            constexpr int vectors_per_row =
                features_per_tile / 4;

            constexpr int vector_count =
                output_tile_size * vectors_per_row;

            static_assert(features_per_tile % 4 == 0);
            static_assert(vector_count % threads == 0);

#pragma unroll
            for (int offset = 0;
                 offset < vector_count;
                 offset += threads)
            {
                const int vector_index =
                    tile_thread + offset;

                const int row =
                    vector_index / vectors_per_row;

                const int feature =
                    (vector_index % vectors_per_row) * 4;

                const int shared_row =
                    shared_row_index<output_tile_size, features_per_tile>(
                        feature,
                        row);

                const std::uint32_t matrix_row =
                    first_row + row;

                const std::uint32_t matrix_feature =
                    feature_base + feature;

                if constexpr (vectorized_io)
                {
                    const float4 value =
                        *reinterpret_cast<const float4 *>(
                            matrix +
                            static_cast<std::size_t>(matrix_row) *
                                input_features +
                            matrix_feature);

                    tile[feature][shared_row] =
                        value.x;

                    tile[feature + 1][shared_row] =
                        value.y;

                    tile[feature + 2][shared_row] =
                        value.z;

                    tile[feature + 3][shared_row] =
                        value.w;
                }
                else
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        tile[feature + i][shared_row] =
                            matrix_row < row_count &&
                                    matrix_feature + i < input_features
                                ? matrix[
                                      static_cast<std::size_t>(matrix_row) *
                                          input_features +
                                      matrix_feature + i]
                                : 0.0F;
                    }
                }
            }
        }

        template <
            int output_tile_size,
            int features_per_tile,
            int rows_per_thread,
            int cols_per_thread,
            bool vectorized_io,
            bool has_bias,
            int feature_partitions>
        __global__ void linear_rocm_float32_swizzled_kernel(
            const float *__restrict__ input,
            const float *__restrict__ weights,
            const float *__restrict__ bias,
            float *__restrict__ result,
            const std::uint32_t batch_size,
            const std::uint32_t input_features,
            const std::uint32_t output_features)
        {
            static_assert(rows_per_thread % 4 == 0);
            static_assert(cols_per_thread % 4 == 0);

            static_assert(
                output_tile_size % rows_per_thread == 0);

            static_assert(
                output_tile_size % cols_per_thread == 0);

            constexpr int threads_per_output_row =
                output_tile_size / cols_per_thread;

            constexpr int threads_per_partition =
                (output_tile_size / rows_per_thread) *
                threads_per_output_row;

            constexpr int threads =
                threads_per_partition * feature_partitions;

            constexpr int row_group_stride =
                output_tile_size * 4 / rows_per_thread;

            constexpr int col_group_stride =
                output_tile_size * 4 / cols_per_thread;

            static_assert(threads % 32 == 0);
            static_assert(threads <= 256);
            static_assert(
                feature_partitions == 1 ||
                (vectorized_io && features_per_tile >= output_tile_size));

            __shared__ __align__(16) float input_tiles
                [feature_partitions]
                [features_per_tile]
                [output_tile_size];

            __shared__ __align__(16) float weight_tiles
                [feature_partitions]
                [features_per_tile]
                [output_tile_size];

            const int thread =
                static_cast<int>(threadIdx.x);

            const int partition =
                feature_partitions == 1 ? 0 : thread / threads_per_partition;
            const int tile_thread =
                feature_partitions == 1 ? thread : thread % threads_per_partition;
            auto &input_tile = input_tiles[partition];
            auto &weight_tile = weight_tiles[partition];

            const int row_start =
                (tile_thread / threads_per_output_row) * 4;

            const int col_start =
                (tile_thread % threads_per_output_row) * 4;

            const std::uint32_t batch_start =
                blockIdx.y * output_tile_size;

            const std::uint32_t output_start =
                blockIdx.x * output_tile_size;

            const std::uint32_t features_per_partition =
                input_features / feature_partitions;
            const std::uint32_t feature_start =
                partition * features_per_partition;
            const std::uint32_t feature_end =
                feature_start + features_per_partition;

            float sums
                [rows_per_thread]
                [cols_per_thread] = {};

            for (std::uint32_t feature_base = feature_start;
                 feature_base < feature_end;
                 feature_base += features_per_tile)
            {
                load_swizzled_tile<
                    output_tile_size,
                    features_per_tile,
                    threads_per_partition,
                    vectorized_io>(
                    input,
                    batch_start,
                    batch_size,
                    input_features,
                    feature_base,
                    tile_thread,
                    input_tile);

                load_swizzled_tile<
                    output_tile_size,
                    features_per_tile,
                    threads_per_partition,
                    vectorized_io>(
                    weights,
                    output_start,
                    output_features,
                    input_features,
                    feature_base,
                    tile_thread,
                    weight_tile);

                __syncthreads();

#pragma unroll
                for (int k = 0;
                     k < features_per_tile;
                     ++k)
                {
                    float input_values[rows_per_thread];
                    float weight_values[cols_per_thread];

#pragma unroll
                    for (int row = 0;
                         row < rows_per_thread;
                         row += 4)
                    {
                        const int index =
                            shared_row_index<output_tile_size, features_per_tile>(
                                k,
                                row_start +
                                    (row / 4) * row_group_stride);

                        const float4 value =
                            *reinterpret_cast<const float4 *>(
                                &input_tile[k][index]);

                        input_values[row] =
                            value.x;

                        input_values[row + 1] =
                            value.y;

                        input_values[row + 2] =
                            value.z;

                        input_values[row + 3] =
                            value.w;
                    }

#pragma unroll
                    for (int col = 0;
                         col < cols_per_thread;
                         col += 4)
                    {
                        const int index =
                            shared_row_index<output_tile_size, features_per_tile>(
                                k,
                                col_start +
                                    (col / 4) * col_group_stride);

                        const float4 value =
                            *reinterpret_cast<const float4 *>(
                                &weight_tile[k][index]);

                        weight_values[col] =
                            value.x;

                        weight_values[col + 1] =
                            value.y;

                        weight_values[col + 2] =
                            value.z;

                        weight_values[col + 3] =
                            value.w;
                    }

#pragma unroll
                    for (int row = 0;
                         row < rows_per_thread;
                         ++row)
                    {
#pragma unroll
                        for (int col = 0;
                             col < cols_per_thread;
                             ++col)
                        {
                            sums[row][col] = fmaf(
                                input_values[row],
                                weight_values[col],
                                sums[row][col]);
                        }
                    }
                }

                __syncthreads();
            }

            if constexpr (feature_partitions > 1)
            {
                // Reuse the LDS input tiles to hold the partial output tiles.
#pragma unroll
                for (int row = 0; row < rows_per_thread; ++row)
                {
                    const int tile_row = row_start + row % 4 + (row / 4) * row_group_stride;
#pragma unroll
                    for (int col = 0; col < cols_per_thread; ++col)
                    {
                        const int tile_col = col_start + col % 4 + (col / 4) * col_group_stride;
                        input_tile[tile_row][tile_col] = sums[row][col];
                    }
                }
                __syncthreads();

                for (int index = thread; index < output_tile_size * output_tile_size; index += threads)
                {
                    const int row = index / output_tile_size;
                    const int col = index % output_tile_size;
                    float value = input_tiles[0][row][col];
#pragma unroll
                    for (int part = 1; part < feature_partitions; ++part)
                    {
                        value += input_tiles[part][row][col];
                    }

                    const std::uint32_t output = output_start + col;
                    if constexpr (has_bias)
                    {
                        value += bias[output];
                    }
                    result[static_cast<std::size_t>(batch_start + row) * output_features + output] = value;
                }
            }
            else if constexpr (vectorized_io)
            {
#pragma unroll
                for (int col = 0;
                     col < cols_per_thread;
                     col += 4)
                {
                    const std::uint32_t output =
                        output_start +
                        col_start +
                        (col / 4) * col_group_stride;

                    float4 bias_values{};

                    if constexpr (has_bias)
                    {
                        bias_values =
                            *reinterpret_cast<const float4 *>(
                                bias + output);
                    }

#pragma unroll
                    for (int row = 0;
                         row < rows_per_thread;
                         ++row)
                    {
                        const std::uint32_t batch =
                            batch_start +
                            row_start +
                            row % 4 +
                            (row / 4) * row_group_stride;

                        float4 values = make_float4(
                            sums[row][col],
                            sums[row][col + 1],
                            sums[row][col + 2],
                            sums[row][col + 3]);

                        if constexpr (has_bias)
                        {
                            values.x += bias_values.x;
                            values.y += bias_values.y;
                            values.z += bias_values.z;
                            values.w += bias_values.w;
                        }

                        *reinterpret_cast<float4 *>(
                            result +
                            static_cast<std::size_t>(batch) *
                                output_features +
                            output) = values;
                    }
                }
            }
            else
            {
#pragma unroll
                for (int col = 0;
                     col < cols_per_thread;
                     ++col)
                {
                    const std::uint32_t output =
                        output_start +
                        col_start +
                        col % 4 +
                        (col / 4) * col_group_stride;

                    if (output < output_features)
                    {
                        float bias_value = 0.0F;

                        if constexpr (has_bias)
                        {
                            bias_value = bias[output];
                        }

#pragma unroll
                        for (int row = 0;
                             row < rows_per_thread;
                             ++row)
                        {
                            const std::uint32_t batch =
                                batch_start +
                                row_start +
                                row % 4 +
                                (row / 4) * row_group_stride;

                            if (batch < batch_size)
                            {
                                float value =
                                    sums[row][col];

                                if constexpr (has_bias)
                                {
                                    value += bias_value;
                                }

                                result[
                                    static_cast<std::size_t>(batch) *
                                        output_features +
                                    output] = value;
                            }
                        }
                    }
                }
            }
        }

        template <
            int output_tile_size,
            int features_per_tile,
            int rows_per_thread,
            int cols_per_thread,
            bool vectorized_io,
            int feature_partitions = 1>
        void launch_swizzled_linear_kernel(
            const float *input,
            const float *weights,
            const float *bias,
            float *result,
            const std::uint32_t batch_size,
            const std::uint32_t input_features,
            const std::uint32_t output_features)
        {
            constexpr int threads =
                (output_tile_size / rows_per_thread) *
                (output_tile_size / cols_per_thread) *
                feature_partitions;

            const dim3 block(threads);

            const dim3 grid(
                divide_up(
                    output_features,
                    output_tile_size),
                divide_up(
                    batch_size,
                    output_tile_size));

            if (bias != nullptr)
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(
                        linear_rocm_float32_swizzled_kernel<
                            output_tile_size,
                            features_per_tile,
                            rows_per_thread,
                            cols_per_thread,
                            vectorized_io,
                            true,
                            feature_partitions>),
                    grid,
                    block,
                    0,
                    0,
                    input,
                    weights,
                    bias,
                    result,
                    batch_size,
                    input_features,
                    output_features);
            }
            else
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(
                        linear_rocm_float32_swizzled_kernel<
                            output_tile_size,
                            features_per_tile,
                            rows_per_thread,
                            cols_per_thread,
                            vectorized_io,
                            false,
                            feature_partitions>),
                    grid,
                    block,
                    0,
                    0,
                    input,
                    weights,
                    nullptr,
                    result,
                    batch_size,
                    input_features,
                    output_features);
            }
        }

    }

    void linear_rocm_float32(
        const Tensor &input,
        const Tensor &weights,
        const Tensor *bias,
        Tensor &result)
    {
        const auto batch_size =
            static_cast<std::uint32_t>(input.shape()[0]);

        const auto input_features =
            static_cast<std::uint32_t>(input.shape()[1]);

        const auto output_features =
            static_cast<std::uint32_t>(weights.shape()[0]);

        if (batch_size == 0U ||
            input_features == 0U ||
            output_features == 0U)
        {
            return;
        }

        const auto *input_data =
            static_cast<const float *>(input.data());

        const auto *weights_data =
            static_cast<const float *>(weights.data());

        const auto *bias_data =
            bias != nullptr
                ? static_cast<const float *>(bias->data())
                : nullptr;

        auto *result_data =
            static_cast<float *>(result.data());

        constexpr int small_outputs_per_thread = 2;
        constexpr int small_tile_size = block_size * small_outputs_per_thread;
        constexpr int large_outputs_per_thread = 4;

        constexpr int large_tile_size =
            block_size * large_outputs_per_thread;

        constexpr int wide_tile_size = 128;

        constexpr std::uint64_t min_large_tile_count = 128;

        const auto large_tile_count =
            static_cast<std::uint64_t>(
                divide_up(
                    batch_size,
                    large_tile_size)) *
            divide_up(
                output_features,
                large_tile_size);

        const auto wide_tile_count =
            static_cast<std::uint64_t>(
                divide_up(
                    batch_size,
                    wide_tile_size)) *
            divide_up(
                output_features,
                wide_tile_size);

        const bool has_wide_grid =
            wide_tile_count >= min_large_tile_count;

        const auto address_bits =
            reinterpret_cast<std::uintptr_t>(input_data) |
            reinterpret_cast<std::uintptr_t>(weights_data) |
            reinterpret_cast<std::uintptr_t>(bias_data) |
            reinterpret_cast<std::uintptr_t>(result_data);

        const bool aligned_addresses =
            address_bits % alignof(float4) == 0;

        const bool can_vectorize =
            large_tile_count >= min_large_tile_count &&
            aligned_addresses &&
            batch_size % large_tile_size == 0 &&
            output_features % large_tile_size == 0 &&
            input_features % feature_tile_size == 0;

        constexpr int partitioned_output_tile_size = 16;
        constexpr int partitioned_feature_tile_size = 16;
        constexpr int feature_partitions = 16;
        constexpr std::uint64_t max_small_tile_count = 128;
        const auto small_tile_count =
            static_cast<std::uint64_t>(divide_up(batch_size, small_tile_size)) *
            divide_up(output_features, small_tile_size);
        if (input_features >= 4096 &&
            aligned_addresses &&
            batch_size % partitioned_output_tile_size == 0 &&
            output_features % partitioned_output_tile_size == 0 &&
            input_features % (partitioned_feature_tile_size * feature_partitions) == 0 &&
            small_tile_count <= max_small_tile_count)
        {
            constexpr int wide_feature_partitions = 4;
            constexpr std::uint64_t min_reuse_tile_count = 64;
            if (input_features >= 16384 &&
                small_tile_count >= min_reuse_tile_count &&
                batch_size % small_tile_size == 0 &&
                output_features % small_tile_size == 0)
            {
                // Wider tiles reuse more operands while keeping the same LDS footprint.
                launch_swizzled_linear_kernel<
                    small_tile_size,
                    feature_tile_size,
                    4,
                    4,
                    true,
                    wide_feature_partitions>(
                    input_data,
                    weights_data,
                    bias_data,
                    result_data,
                    batch_size,
                    input_features,
                    output_features);
            }
            else
            {
                launch_swizzled_linear_kernel<
                    partitioned_output_tile_size,
                    partitioned_feature_tile_size,
                    4,
                    4,
                    true,
                    feature_partitions>(
                    input_data,
                    weights_data,
                    bias_data,
                    result_data,
                    batch_size,
                    input_features,
                    output_features);
            }
        }
        else if (can_vectorize)
        {
            if (input_features >= 8192 &&
                has_wide_grid &&
                batch_size % wide_tile_size == 0 &&
                output_features % wide_tile_size == 0)
            {
                launch_swizzled_linear_kernel<
                    wide_tile_size,
                    16,
                    8,
                    8,
                    true>(
                    input_data,
                    weights_data,
                    bias_data,
                    result_data,
                    batch_size,
                    input_features,
                    output_features);
            }
            else
            {
                launch_swizzled_linear_kernel<
                    large_tile_size,
                    feature_tile_size,
                    8,
                    4,
                    true>(
                    input_data,
                    weights_data,
                    bias_data,
                    result_data,
                    batch_size,
                    input_features,
                    output_features);
            }
        }
        else if (has_wide_grid)
        {
            launch_swizzled_linear_kernel<
                wide_tile_size,
                16,
                8,
                8,
                false>(
                input_data,
                weights_data,
                bias_data,
                result_data,
                batch_size,
                input_features,
                output_features);
        }
        else if (large_tile_count >= min_large_tile_count)
        {
            launch_linear_kernel<
                large_outputs_per_thread>(
                input_data,
                weights_data,
                bias_data,
                result_data,
                batch_size,
                input_features,
                output_features);
        }
        else
        {
            launch_linear_kernel<small_outputs_per_thread>(
                input_data,
                weights_data,
                bias_data,
                result_data,
                batch_size,
                input_features,
                output_features);
        }

        check_hip(
            hipGetLastError(),
            "ROCm linear float32 kernel launch failed");
    }

}
