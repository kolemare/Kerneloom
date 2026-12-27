#include <kernels/rocm/linear/backward_linear_rocm_float32.hiph>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace kl
{

    namespace
    {
        inline unsigned int backward_divide_up(std::uint32_t size, unsigned int tile)
        {
            return size / tile + (size % tile != 0);
        }

        template <int tile_size, int reduction_tile>
        __device__ __forceinline__ int backward_shared_column(int reduction, int column)
        {
            constexpr int bank_columns = tile_size < 32 ? tile_size : 32;
            return column ^ ((reduction / 4) * (bank_columns * 4 / reduction_tile));
        }

        template <bool vectorized, bool check_bounds>
        __device__ __forceinline__ float4 load_backward_vector(
            const float *matrix, std::uint32_t row, std::uint32_t col,
            std::uint32_t rows, std::uint32_t cols)
        {
            if constexpr (check_bounds)
            {
                if (row >= rows || col >= cols)
                {
                    return {};
                }
            }

            const float *values = matrix + static_cast<std::size_t>(row) * cols + col;
            if constexpr (vectorized)
            {
                // The contiguous dimension is divisible by four, including at a tile edge.
                return *reinterpret_cast<const float4 *>(values);
            }
            else
            {
                return make_float4(
                    values[0],
                    !check_bounds || cols - col > 1 ? values[1] : 0.0F,
                    !check_bounds || cols - col > 2 ? values[2] : 0.0F,
                    !check_bounds || cols - col > 3 ? values[3] : 0.0F);
            }
        }

        template <int tile_size, int reduction_tile, int threads_per_partition,
                  bool reduction_major, bool vectorized, bool check_bounds>
        __device__ __forceinline__ void load_backward_tile(
            const float *matrix, std::uint32_t axis_start, std::uint32_t reduction_start,
            std::uint32_t axis_size, std::uint32_t reduction_size, int tile_thread,
            float (&tile)[reduction_tile][tile_size])
        {
            constexpr int vectors_per_row = (reduction_major ? tile_size : reduction_tile) / 4;
            constexpr int vector_count = tile_size * reduction_tile / 4;
            static_assert(vector_count % threads_per_partition == 0);

#pragma unroll
            for (int offset = 0; offset < vector_count; offset += threads_per_partition)
            {
                const int index = tile_thread + offset;
                const int row = index / vectors_per_row;
                const int col = (index % vectors_per_row) * 4;
                if constexpr (reduction_major)
                {
                    const float4 values = load_backward_vector<vectorized, check_bounds>(
                        matrix, reduction_start + row, axis_start + col, reduction_size, axis_size);
                    const int shared_col = backward_shared_column<tile_size, reduction_tile>(row, col);
                    *reinterpret_cast<float4 *>(&tile[row][shared_col]) = values;
                }
                else
                {
                    const float4 values = load_backward_vector<vectorized, check_bounds>(
                        matrix, axis_start + row, reduction_start + col, axis_size, reduction_size);
                    const int shared_col = backward_shared_column<tile_size, reduction_tile>(col, row);
                    tile[col][shared_col] = values.x;
                    tile[col + 1][shared_col] = values.y;
                    tile[col + 2][shared_col] = values.z;
                    tile[col + 3][shared_col] = values.w;
                }
            }
        }

        template <int tile_size, int reduction_tile, int threads_per_partition,
                  bool reduction_major, bool vectorized>
        __device__ __forceinline__ void stage_backward_tile(
            const float *matrix, std::uint32_t axis_start, std::uint32_t reduction_start,
            std::uint32_t axis_size, std::uint32_t reduction_size, int tile_thread,
            float (&tile)[reduction_tile][tile_size])
        {
            if (axis_size - axis_start >= tile_size && reduction_size - reduction_start >= reduction_tile)
            {
                load_backward_tile<tile_size, reduction_tile, threads_per_partition, reduction_major, vectorized, false>(
                    matrix, axis_start, reduction_start, axis_size, reduction_size, tile_thread, tile);
            }
            else
            {
                load_backward_tile<tile_size, reduction_tile, threads_per_partition, reduction_major, vectorized, true>(
                    matrix, axis_start, reduction_start, axis_size, reduction_size, tile_thread, tile);
            }
        }

        template <int tile_size, int reduction_tile, int rows_per_thread, int cols_per_thread,
                  bool transpose_left, bool vectorized, bool has_bias, int partitions>
        __device__ __forceinline__ void backward_linear_matmul_tile(
            const float *__restrict__ left, const float *__restrict__ right,
            float *__restrict__ result, float *__restrict__ grad_bias,
            std::uint32_t rows, std::uint32_t cols, std::uint32_t reduction_size,
            float (&left_tiles)[partitions][reduction_tile][tile_size],
            float (&right_tiles)[partitions][reduction_tile][tile_size])
        {
            constexpr int threads_per_row = tile_size / cols_per_thread;
            constexpr int threads_per_partition = (tile_size / rows_per_thread) * threads_per_row;
            constexpr int row_group_stride = tile_size * 4 / rows_per_thread;
            constexpr int col_group_stride = tile_size * 4 / cols_per_thread;
            static_assert(partitions == 1 || reduction_tile >= tile_size);

            const int thread = static_cast<int>(threadIdx.x);
            const int partition = partitions == 1 ? 0 : thread / threads_per_partition;
            const int tile_thread = partitions == 1 ? thread : thread % threads_per_partition;
            auto &left_tile = left_tiles[partition];
            auto &right_tile = right_tiles[partition];

            const int row_start = (tile_thread / threads_per_row) * 4;
            const int col_start = (tile_thread % threads_per_row) * 4;
            const std::uint32_t tile_row = blockIdx.y * tile_size;
            const std::uint32_t tile_col = blockIdx.x * tile_size;
            const std::uint32_t partition_size = reduction_size / partitions;
            const std::size_t reduction_start = static_cast<std::size_t>(partition) * partition_size;
            const std::size_t reduction_end = reduction_start + partition_size;

            // Every row has one bias writer, in the first output tile along the column axis.
            const bool bias_owner = has_bias && blockIdx.x == 0 && col_start == 0;
            float sums[rows_per_thread][cols_per_thread] = {};
            float bias_sums[rows_per_thread] = {};

            for (std::size_t base = reduction_start; base < reduction_end; base += reduction_tile)
            {
                stage_backward_tile<tile_size, reduction_tile, threads_per_partition, transpose_left, vectorized>(
                    left, tile_row, static_cast<std::uint32_t>(base), rows, reduction_size, tile_thread, left_tile);
                stage_backward_tile<tile_size, reduction_tile, threads_per_partition, true, vectorized>(
                    right, tile_col, static_cast<std::uint32_t>(base), cols, reduction_size, tile_thread, right_tile);
                __syncthreads();

                if constexpr (has_bias)
                {
                    if (bias_owner)
                    {
#pragma unroll
                        for (int row = 0; row < rows_per_thread; ++row)
                        {
                            const int r = row_start + row % 4 + (row / 4) * row_group_stride;
                                float tile_sum = 0.0F;
#pragma unroll
                            for (int k = 0; k < reduction_tile; ++k)
                            {
                                    tile_sum += left_tile[k][backward_shared_column<tile_size, reduction_tile>(k, r)];
                            }
                                bias_sums[row] += tile_sum;
                        }
                    }
                }

#pragma unroll
                for (int k = 0; k < reduction_tile; ++k)
                {
                    float left_values[rows_per_thread];
                    float right_values[cols_per_thread];
#pragma unroll
                    for (int row = 0; row < rows_per_thread; row += 4)
                    {
                        const int index = backward_shared_column<tile_size, reduction_tile>(
                            k, row_start + (row / 4) * row_group_stride);
                        const float4 values = *reinterpret_cast<const float4 *>(&left_tile[k][index]);
                        left_values[row] = values.x;
                        left_values[row + 1] = values.y;
                        left_values[row + 2] = values.z;
                        left_values[row + 3] = values.w;
                    }
#pragma unroll
                    for (int col = 0; col < cols_per_thread; col += 4)
                    {
                        const int index = backward_shared_column<tile_size, reduction_tile>(
                            k, col_start + (col / 4) * col_group_stride);
                        const float4 values = *reinterpret_cast<const float4 *>(&right_tile[k][index]);
                        right_values[col] = values.x;
                        right_values[col + 1] = values.y;
                        right_values[col + 2] = values.z;
                        right_values[col + 3] = values.w;
                    }

#pragma unroll
                    for (int row = 0; row < rows_per_thread; ++row)
                    {
#pragma unroll
                        for (int col = 0; col < cols_per_thread; ++col)
                        {
                            sums[row][col] = fmaf(left_values[row], right_values[col], sums[row][col]);
                        }
                    }
                }

                __syncthreads();
            }

            if constexpr (partitions > 1)
            {
                // All partitions have finished reading these tiles, so reuse them for the partial results.
#pragma unroll
                for (int row = 0; row < rows_per_thread; ++row)
                {
                    const int r = row_start + row % 4 + (row / 4) * row_group_stride;
#pragma unroll
                    for (int col = 0; col < cols_per_thread; ++col)
                    {
                        const int c = col_start + col % 4 + (col / 4) * col_group_stride;
                        left_tile[r][c] = sums[row][col];
                    }
                    if constexpr (has_bias)
                    {
                        if (bias_owner)
                        {
                            right_tile[0][r] = bias_sums[row];
                        }
                    }
                }

                __syncthreads();

                // The split path is selected only for whole output tiles.
                constexpr int block_threads = threads_per_partition * partitions;
                for (int index = thread; index < tile_size * tile_size; index += block_threads)
                {
                    const int row = index / tile_size;
                    const int col = index % tile_size;
                    float value = left_tiles[0][row][col];
#pragma unroll
                    for (int part = 1; part < partitions; ++part)
                    {
                        value += left_tiles[part][row][col];
                    }
                    result[static_cast<std::size_t>(tile_row + row) * cols + tile_col + col] = value;
                }

                if constexpr (has_bias)
                {
                    if (blockIdx.x == 0 && thread < tile_size)
                    {
                        float value = right_tiles[0][0][thread];
#pragma unroll
                        for (int part = 1; part < partitions; ++part)
                        {
                            value += right_tiles[part][0][thread];
                        }
                        grad_bias[tile_row + thread] = value;
                    }
                }
            }
            else
            {
#pragma unroll
                for (int row = 0; row < rows_per_thread; ++row)
                {
                    const std::uint32_t r = tile_row + row_start + row % 4 + (row / 4) * row_group_stride;
                    if (r >= rows)
                    {
                        continue;
                    }

                    if constexpr (has_bias)
                    {
                        if (bias_owner)
                        {
                            grad_bias[r] = bias_sums[row];
                        }
                    }

#pragma unroll
                    for (int col = 0; col < cols_per_thread; col += 4)
                    {
                        const std::uint32_t c = tile_col + col_start + (col / 4) * col_group_stride;
                        if (c >= cols)
                        {
                            continue;
                        }

                        float *values = result + static_cast<std::size_t>(r) * cols + c;
                        if constexpr (vectorized)
                        {
                            *reinterpret_cast<float4 *>(values) = make_float4(
                                sums[row][col], sums[row][col + 1], sums[row][col + 2], sums[row][col + 3]);
                        }
                        else
                        {
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                if (cols - c > i)
                                {
                                    values[i] = sums[row][col + i];
                                }
                            }
                        }
                    }
                }
            }
        }

        constexpr int batch_one_columns = 32;
        constexpr int batch_one_partitions = 4;

        template <bool batch_one, int tile_size = 32, int reduction_tile = 16,
                  int rows_per_thread = 4, int cols_per_thread = 4, bool vectorized = false, int partitions = 1>
        __global__ void backward_linear_grad_input_kernel(
            const float *__restrict__ grad_output, const float *__restrict__ weights,
            float *__restrict__ grad_input, std::uint32_t batch_size,
            std::uint32_t input_features, std::uint32_t output_features)
        {
            if constexpr (batch_one)
            {
                __shared__ float partials[batch_one_partitions][batch_one_columns];

                const int lane = threadIdx.x % batch_one_columns;
                const int partition = threadIdx.x / batch_one_columns;
                const std::uint32_t col = blockIdx.x * batch_one_columns + lane;

                float sum = 0.0F;
                if (col < input_features)
                {
                    for (std::size_t out = partition; out < output_features; out += batch_one_partitions)
                    {
                        sum = fmaf(grad_output[out], weights[out * input_features + col], sum);
                    }
                }
                partials[partition][lane] = sum;
                __syncthreads();

                if (partition == 0 && col < input_features)
                {
#pragma unroll
                    for (int part = 1; part < batch_one_partitions; ++part)
                    {
                        sum += partials[part][lane];
                    }
                    grad_input[col] = sum;
                }
            }
            else
            {
                __shared__ __align__(16) float left_tiles[partitions][reduction_tile][tile_size];
                __shared__ __align__(16) float right_tiles[partitions][reduction_tile][tile_size];
                backward_linear_matmul_tile<tile_size, reduction_tile, rows_per_thread, cols_per_thread,
                                             false, vectorized, false, partitions>(
                    grad_output, weights, grad_input, nullptr, batch_size, input_features,
                    output_features, left_tiles, right_tiles);
            }
        }

        template <bool has_bias, bool batch_one, int tile_size = 32, int reduction_tile = 16,
                  int rows_per_thread = 4, int cols_per_thread = 4, bool vectorized = false, int partitions = 1>
        __global__ void backward_linear_grad_weights_kernel(
            const float *__restrict__ grad_output, const float *__restrict__ input,
            float *__restrict__ grad_weights, float *__restrict__ grad_bias,
            std::uint32_t output_features, std::uint32_t input_features, std::uint32_t batch_size)
        {
            if constexpr (batch_one)
            {
                const std::size_t size = static_cast<std::size_t>(input_features) * output_features;
                const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                if (index < size)
                {
                    const std::size_t row = index / input_features;
                    const auto col = static_cast<std::uint32_t>(index % input_features);
                    const float grad = grad_output[row];
                    grad_weights[index] = grad * input[col];
                    if constexpr (has_bias)
                    {
                        if (col == 0)
                        {
                            grad_bias[row] = grad;
                        }
                    }
                }
            }
            else
            {
                __shared__ __align__(16) float left_tiles[partitions][reduction_tile][tile_size];
                __shared__ __align__(16) float right_tiles[partitions][reduction_tile][tile_size];
                backward_linear_matmul_tile<tile_size, reduction_tile, rows_per_thread, cols_per_thread,
                                             true, vectorized, has_bias, partitions>(
                    grad_output, input, grad_weights, grad_bias, output_features, input_features,
                    batch_size, left_tiles, right_tiles);
            }
        }

        template <int tile_size, int reduction_tile, int rows_per_thread, int cols_per_thread,
                  bool transpose_left, bool vectorized, bool has_bias, int partitions = 1>
        inline void launch_backward_linear_matmul(
            const float *left, const float *right, float *result, float *grad_bias,
            std::uint32_t rows, std::uint32_t cols, std::uint32_t reduction_size)
        {
            constexpr int threads = (tile_size / rows_per_thread) * (tile_size / cols_per_thread) * partitions;
            // A zero-width weight gradient still needs one block per tile of bias entries.
            const dim3 grid(cols == 0 ? 1U : backward_divide_up(cols, tile_size), backward_divide_up(rows, tile_size));
            if constexpr (transpose_left)
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(backward_linear_grad_weights_kernel<has_bias, false, tile_size, reduction_tile,
                        rows_per_thread, cols_per_thread, vectorized, partitions>),
                    grid, dim3(threads), 0, 0, left, right, result, grad_bias, rows, cols, reduction_size);
            }
            else
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(backward_linear_grad_input_kernel<false, tile_size, reduction_tile,
                        rows_per_thread, cols_per_thread, vectorized, partitions>),
                    grid, dim3(threads), 0, 0, left, right, result, rows, cols, reduction_size);
            }
        }

        template <bool transpose_left, bool vectorized, bool has_bias>
        inline void select_backward_linear_tiles(
            const float *left, const float *right, float *result, float *grad_bias,
            std::uint32_t rows, std::uint32_t cols, std::uint32_t reduction_size)
        {
            if constexpr (vectorized)
            {
                const auto small_grid = static_cast<std::uint64_t>(backward_divide_up(rows, 32)) *
                                        backward_divide_up(cols, 32);
                if (reduction_size >= 4096 && rows % 16 == 0 && cols != 0 && cols % 16 == 0 &&
                    reduction_size % (16 * 16) == 0 && small_grid <= 128)
                {
                    if (reduction_size >= 16384 && small_grid >= 64 && rows % 32 == 0 && cols % 32 == 0)
                    {
                        // Reuse more operands per block on very long reductions.
                        launch_backward_linear_matmul<32, 32, 4, 4, transpose_left, true, has_bias, 4>(
                            left, right, result, grad_bias, rows, cols, reduction_size);
                    }
                    else
                    {
                        launch_backward_linear_matmul<16, 16, 4, 4, transpose_left, true, has_bias, 16>(
                            left, right, result, grad_bias, rows, cols, reduction_size);
                    }
                    return;
                }
            }

            const auto medium_grid = static_cast<std::uint64_t>(backward_divide_up(rows, 64)) *
                                     backward_divide_up(cols, 64);
            if (reduction_size >= 8192 &&
                static_cast<std::uint64_t>(backward_divide_up(rows, 128)) * backward_divide_up(cols, 128) >= 128)
            {
                launch_backward_linear_matmul<128, 16, 8, 8, transpose_left, vectorized, has_bias>(
                    left, right, result, grad_bias, rows, cols, reduction_size);
            }
            else if (medium_grid >= 128)
            {
                launch_backward_linear_matmul<64, 32, 8, 4, transpose_left, vectorized, has_bias>(
                    left, right, result, grad_bias, rows, cols, reduction_size);
            }
            else
            {
                launch_backward_linear_matmul<32, 16, 4, 4, transpose_left, vectorized, has_bias>(
                    left, right, result, grad_bias, rows, cols, reduction_size);
            }
        }

        template <bool transpose_left, bool has_bias>
        inline void dispatch_backward_linear_matmul(
            const float *left, const float *right, float *result, float *grad_bias,
            std::uint32_t rows, std::uint32_t cols, std::uint32_t reduction_size)
        {
            const auto address_bits = reinterpret_cast<std::uintptr_t>(left) |
                                      reinterpret_cast<std::uintptr_t>(right) |
                                      reinterpret_cast<std::uintptr_t>(result);
            const std::uint32_t left_stride = transpose_left ? rows : reduction_size;
            if (address_bits % alignof(float4) == 0 && cols % 4 == 0 && left_stride % 4 == 0)
            {
                select_backward_linear_tiles<transpose_left, true, has_bias>(
                    left, right, result, grad_bias, rows, cols, reduction_size);
            }
            else
            {
                select_backward_linear_tiles<transpose_left, false, has_bias>(
                    left, right, result, grad_bias, rows, cols, reduction_size);
            }
        }

        inline void check_backward_linear_hip_launch(const char *message)
        {
            const hipError_t error = hipGetLastError();
            if (error != hipSuccess)
            {
                throw std::runtime_error(std::string(message) + ": " + hipGetErrorString(error));
            }
        }

        template <bool has_bias>
        void launch_grad_weights(
            const float *input, const float *grad_output, float *grad_weights, float *grad_bias,
            std::uint32_t batch_size, std::uint32_t input_features, std::uint32_t output_features)
        {
            if (batch_size == 1 && input_features != 0)
            {
                constexpr unsigned int threads = 256;
                const std::size_t size = static_cast<std::size_t>(input_features) * output_features;
                const auto blocks = static_cast<unsigned int>((size + threads - 1) / threads);
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(backward_linear_grad_weights_kernel<has_bias, true>),
                    dim3(blocks), dim3(threads), 0, 0,
                    grad_output, input, grad_weights, grad_bias, output_features, input_features, batch_size);
            }
            else
            {
                dispatch_backward_linear_matmul<true, has_bias>(
                    grad_output, input, grad_weights, grad_bias, output_features, input_features, batch_size);
            }
        }
    }

    void backward_linear_grad_input_rocm_float32(
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input)
    {
        const auto batch_size = static_cast<std::uint32_t>(grad_output.shape()[0]);
        const auto output_features = static_cast<std::uint32_t>(grad_output.shape()[1]);
        const auto input_features = static_cast<std::uint32_t>(weights.shape()[1]);
        if (batch_size == 0 || input_features == 0 || output_features == 0)
        {
            return;
        }

        const auto *weights_data = static_cast<const float *>(weights.data());
        const auto *grad_output_data = static_cast<const float *>(grad_output.data());
        auto *grad_input_data = static_cast<float *>(grad_input.data());
        if (batch_size == 1 && input_features >= batch_one_columns)
        {
            const auto blocks = backward_divide_up(input_features, batch_one_columns);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(backward_linear_grad_input_kernel<true>),
                dim3(blocks), dim3(batch_one_columns * batch_one_partitions), 0, 0,
                grad_output_data, weights_data, grad_input_data, batch_size, input_features, output_features);
        }
        else
        {
            dispatch_backward_linear_matmul<false, false>(
                grad_output_data, weights_data, grad_input_data, nullptr,
                batch_size, input_features, output_features);
        }
        check_backward_linear_hip_launch("ROCm backward linear grad_input kernel launch failed");
    }

    void backward_linear_grad_weights_rocm_float32(
        const Tensor &input,
        const Tensor &grad_output,
        Tensor &grad_weights,
        Tensor *grad_bias)
    {
        const auto batch_size = static_cast<std::uint32_t>(input.shape()[0]);
        const auto input_features = static_cast<std::uint32_t>(input.shape()[1]);
        const auto output_features = static_cast<std::uint32_t>(grad_output.shape()[1]);
        if (batch_size == 0 || output_features == 0 || (input_features == 0 && grad_bias == nullptr))
        {
            return;
        }

        const auto *input_data = static_cast<const float *>(input.data());
        const auto *grad_output_data = static_cast<const float *>(grad_output.data());
        auto *grad_weights_data = static_cast<float *>(grad_weights.data());
        if (grad_bias != nullptr)
        {
            launch_grad_weights<true>(
                input_data, grad_output_data, grad_weights_data, static_cast<float *>(grad_bias->data()),
                batch_size, input_features, output_features);
        }
        else
        {
            launch_grad_weights<false>(
                input_data, grad_output_data, grad_weights_data, nullptr,
                batch_size, input_features, output_features);
        }
        check_backward_linear_hip_launch("ROCm backward linear grad_weights kernel launch failed");
    }

    void backward_linear_rocm_float32(
        const Tensor &input,
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input,
        Tensor &grad_weights,
        Tensor *grad_bias)
    {
        backward_linear_grad_input_rocm_float32(
            weights,
            grad_output,
            grad_input);

        backward_linear_grad_weights_rocm_float32(
            input,
            grad_output,
            grad_weights,
            grad_bias);
    }

}
