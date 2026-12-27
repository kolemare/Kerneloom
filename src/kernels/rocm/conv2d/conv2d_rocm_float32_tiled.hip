#include <kernels/rocm/conv2d/conv2d_rocm_float32_tiled.hiph>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace kl
{
    namespace
    {

        void check_hip(hipError_t error, const char *message)
        {
            if (error != hipSuccess)
            {
                throw std::runtime_error(
                    std::string(message) + ": " + hipGetErrorString(error));
            }
        }

        template <typename Index>
        struct Conv2dGeometry
        {
            Index input_height;
            Index input_width;
            Index output_height;
            Index output_width;
            Index output_channels;
            Index input_channels;
            Index filter_height;
            Index filter_width;
            Index stride_height;
            Index stride_width;
            Index padding_height;
            Index padding_width;
        };

        template <typename Index>
        __device__ float recompute_padded_output(
            const float *input,
            const float *filter,
            float sum,
            const Conv2dGeometry<Index> geometry,
            Index output_pixel)
        {
            const auto output_row = output_pixel / geometry.output_width;
            const auto output_col = output_pixel % geometry.output_width;
            for (Index channel = 0; channel < geometry.input_channels; ++channel)
            {
                for (Index row = 0; row < geometry.filter_height; ++row)
                {
                    const auto input_row = output_row * geometry.stride_height + row - geometry.padding_height;
                    if (input_row >= geometry.input_height)
                    {
                        continue;
                    }
                    for (Index col = 0; col < geometry.filter_width; ++col)
                    {
                        const auto input_col = output_col * geometry.stride_width + col - geometry.padding_width;
                        if (input_col < geometry.input_width)
                        {
                            const auto input_index = (channel * geometry.input_height + input_row) * geometry.input_width + input_col;
                            const auto filter_index = (channel * geometry.filter_height + row) * geometry.filter_width + col;
                            sum = fmaf(input[input_index], filter[filter_index], sum);
                        }
                    }
                }
            }
            return sum;
        }

        template <typename Index>
        __host__ __device__ constexpr Index divide_up(Index size, unsigned int tile)
        {
            return size / tile + (size % tile != 0);
        }

        constexpr int pixel_threads = 16;

        // Each workgroup shares filter rows and input patches across a tile of NCHW output.
        // Unit-stride pointwise convolution loads the input planes directly.
        template <int filter_height, int filter_width, int pixels_per_tile, int channels_per_tile,
                  int reduction_tile, int threads_per_block, bool packed_pointwise, bool combine_batches,
                  bool group_spatial_tiles, typename Index>
        __global__ void conv2d_tiled_kernel(
            const float *__restrict__ input,
            const float *__restrict__ filters,
            const float *__restrict__ bias,
            float *__restrict__ result,
            Conv2dGeometry<Index> geometry,
            Index batch_size,
            Index first_tile)
        {
            constexpr int channel_threads = threads_per_block / pixel_threads;
            constexpr int pixels_per_thread = pixels_per_tile / pixel_threads;
            constexpr int channels_per_thread = channels_per_tile / channel_threads;
            static_assert(pixels_per_tile % pixel_threads == 0 && channels_per_tile % channel_threads == 0);
            static_assert(threads_per_block % pixels_per_tile == 0);
            static_assert(reduction_tile * pixels_per_tile % threads_per_block == 0);
            static_assert(reduction_tile * channels_per_tile % threads_per_block == 0);

            __shared__ float pixels[reduction_tile][pixels_per_tile];
            __shared__ float weights[channels_per_tile][reduction_tile + 1];

            const auto input_pixels = geometry.input_height * geometry.input_width;
            const auto output_pixels = geometry.output_height * geometry.output_width;
            const auto input_image_size = geometry.input_channels * input_pixels;
            const auto output_image_size = geometry.output_channels * output_pixels;
            const auto output_positions = combine_batches ? batch_size * output_pixels : output_pixels;
            const auto patch_height = filter_height != 0 ? filter_height : geometry.filter_height;
            const auto patch_width = filter_width != 0 ? filter_width : geometry.filter_width;
            const auto filter_pixels = patch_height * patch_width;
            const auto reduction = geometry.input_channels * filter_pixels;
            Index batch = blockIdx.z;
            Index pixel_tile = blockIdx.x;
            Index channel_tile = blockIdx.y;
            if constexpr (sizeof(Index) > sizeof(std::uint32_t))
            {
                const auto pixel_tiles = divide_up(output_positions, pixels_per_tile);
                const auto channel_tiles = divide_up(geometry.output_channels, channels_per_tile);
                const auto tile = first_tile + blockIdx.x;
                const auto output_plane = tile / pixel_tiles;
                batch = combine_batches ? 0U : output_plane / channel_tiles;
                pixel_tile = tile % pixel_tiles;
                channel_tile = output_plane % channel_tiles;
            }
            else if constexpr (group_spatial_tiles)
            {
                // Switch output channels after a short spatial sweep so input patches can stay cached.
                constexpr Index spatial_tiles_per_group = 8;
                const Index tile = blockIdx.y * gridDim.x + blockIdx.x;
                const Index tiles_per_group = spatial_tiles_per_group * gridDim.y;
                const Index first_pixel_tile = tile / tiles_per_group * spatial_tiles_per_group;
                const Index remaining_pixel_tiles = gridDim.x - first_pixel_tile;
                const Index spatial_tiles = remaining_pixel_tiles < spatial_tiles_per_group
                    ? remaining_pixel_tiles
                    : spatial_tiles_per_group;
                const Index group_tile = tile % tiles_per_group;
                pixel_tile = first_pixel_tile + group_tile % spatial_tiles;
                channel_tile = group_tile / spatial_tiles;
            }
            const auto pixel_base = pixel_tile * pixels_per_tile;
            const auto channel_base = channel_tile * channels_per_tile;
            const auto lane = threadIdx.y * pixel_threads + threadIdx.x;

            if constexpr (!combine_batches)
            {
                input += batch * input_image_size;
                result += batch * output_image_size;
            }

            // Every LDS load round covers the same spatial column for this thread.
            const auto loaded_position = pixel_base + lane % pixels_per_tile;
            const auto loaded_pixel = combine_batches ? loaded_position % output_pixels : loaded_position;
            const auto input_batch_offset = combine_batches
                ? (loaded_position / output_pixels) * input_image_size
                : 0U;
            Index input_row_base = 0;
            Index input_col_base = 0;
            if constexpr (!packed_pointwise)
            {
                const auto output_row = loaded_pixel / geometry.output_width;
                const auto output_col = loaded_pixel % geometry.output_width;
                input_row_base = output_row * geometry.stride_height - geometry.padding_height;
                input_col_base = output_col * geometry.stride_width - geometry.padding_width;
            }

            float initial[channels_per_thread]{};
            float sums[channels_per_thread][pixels_per_thread];
#pragma unroll
            for (int channel = 0; channel < channels_per_thread; ++channel)
            {
                const auto output_channel = channel_base + threadIdx.y + channel * channel_threads;
                if (bias != nullptr && output_channel < geometry.output_channels)
                {
                    initial[channel] = bias[output_channel];
                }
#pragma unroll
                for (int pixel = 0; pixel < pixels_per_thread; ++pixel)
                {
                    sums[channel][pixel] = initial[channel];
                }
            }

            for (Index base = 0; base < reduction; base += reduction_tile)
            {
#pragma unroll
                for (int offset = 0; offset < reduction_tile * pixels_per_tile; offset += threads_per_block)
                {
                    const auto element = lane + offset;
                    const auto local_feature = element / pixels_per_tile;
                    const auto feature = base + local_feature;
                    float value = 0.0F;
                    if (feature < reduction && loaded_position < output_positions)
                    {
                        if constexpr (packed_pointwise)
                        {
                            value = input[input_batch_offset + feature * input_pixels + loaded_pixel];
                        }
                        else
                        {
                            const auto input_channel = feature / filter_pixels;
                            const auto row = input_row_base + (feature % filter_pixels) / patch_width;
                            const auto col = input_col_base + feature % patch_width;
                            if (row < geometry.input_height && col < geometry.input_width)
                            {
                                const auto index = (input_channel * geometry.input_height + row) * geometry.input_width + col;
                                value = input[input_batch_offset + index];
                            }
                        }
                    }
                    pixels[local_feature][element % pixels_per_tile] = value;
                }

#pragma unroll
                for (int offset = 0; offset < channels_per_tile * reduction_tile; offset += threads_per_block)
                {
                    const auto element = lane + offset;
                    const auto local_channel = element / reduction_tile;
                    const auto feature = base + element % reduction_tile;
                    const auto channel = channel_base + local_channel;
                    weights[local_channel][element % reduction_tile] =
                        feature < reduction && channel < geometry.output_channels
                            ? filters[channel * reduction + feature]
                            : 0.0F;
                }

                __syncthreads();

#pragma unroll
                for (int feature = 0; feature < reduction_tile; ++feature)
                {
                    float values[pixels_per_thread];
#pragma unroll
                    for (int pixel = 0; pixel < pixels_per_thread; ++pixel)
                    {
                        values[pixel] = pixels[feature][threadIdx.x + pixel * pixel_threads];
                    }
#pragma unroll
                    for (int channel = 0; channel < channels_per_thread; ++channel)
                    {
                        const auto weight = weights[threadIdx.y + channel * channel_threads][feature];
#pragma unroll
                        for (int pixel = 0; pixel < pixels_per_thread; ++pixel)
                        {
                            sums[channel][pixel] = fmaf(values[pixel], weight, sums[channel][pixel]);
                        }
                    }
                }

                __syncthreads();
            }

#pragma unroll
            for (int channel = 0; channel < channels_per_thread; ++channel)
            {
                const auto output_channel = channel_base + threadIdx.y + channel * channel_threads;
                if (output_channel >= geometry.output_channels)
                {
                    continue;
                }
#pragma unroll
                for (int pixel = 0; pixel < pixels_per_thread; ++pixel)
                {
                    const auto position = pixel_base + threadIdx.x + pixel * pixel_threads;
                    if (position < output_positions)
                    {
                        const auto image = combine_batches ? position / output_pixels : 0U;
                        const auto output_index =
                            output_channel * output_pixels + position + image * (output_image_size - output_pixels);
                        float value = sums[channel][pixel];
                        if constexpr (!packed_pointwise)
                        {
                            // Omit padded taps even when they would multiply a nonfinite weight.
                            if ((geometry.padding_height != 0 || geometry.padding_width != 0) && __builtin_isnan(value))
                            {
                                value = recompute_padded_output(
                                    input + image * input_image_size, filters + output_channel * reduction,
                                    initial[channel], geometry, position - image * output_pixels);
                            }
                        }
                        result[output_index] = value;
                    }
                }
            }
        }

        template <int filter_height, int filter_width, int pixels_per_tile, int channels_per_tile,
                  int reduction_tile, int threads_per_block = 128,
                  bool packed_pointwise = false, bool combine_batches = false,
                  bool group_spatial_tiles = false, typename Index>
        void launch_conv2d_tiles(
            const float *input,
            const float *filters,
            const float *bias,
            float *result,
            const Conv2dGeometry<Index> geometry,
            const Index batch)
        {
            constexpr int channel_threads = threads_per_block / pixel_threads;
            const auto output_pixels = geometry.output_height * geometry.output_width;
            const dim3 block(pixel_threads, channel_threads);
            const auto pixel_tiles = divide_up(output_pixels * (combine_batches ? batch : 1U), pixels_per_tile);
            const auto channel_tiles = divide_up(geometry.output_channels, channels_per_tile);
            const auto image_tiles = combine_batches ? 1U : batch;
            if constexpr (sizeof(Index) > sizeof(std::uint32_t))
            {
                // A linear grid avoids the Y and Z limits for wide channel counts and batches.
                constexpr Index max_tiles_per_launch = std::numeric_limits<int>::max() / pixel_threads;
                const auto total_tiles = pixel_tiles * channel_tiles * image_tiles;
                for (Index first_tile = 0; first_tile < total_tiles;)
                {
                    const auto tiles = std::min(total_tiles - first_tile, max_tiles_per_launch);
                    conv2d_tiled_kernel<filter_height, filter_width, pixels_per_tile, channels_per_tile,
                                        reduction_tile, threads_per_block, packed_pointwise, combine_batches,
                                        group_spatial_tiles>
                        <<<dim3(static_cast<unsigned int>(tiles)), block>>>(
                            input, filters, bias, result, geometry, batch, first_tile);
                    check_hip(hipGetLastError(), "ROCm tiled conv2d kernel launch failed");
                    first_tile += tiles;
                }
            }
            else
            {
                const dim3 grid(pixel_tiles, channel_tiles, image_tiles);
                conv2d_tiled_kernel<filter_height, filter_width, pixels_per_tile, channels_per_tile,
                                    reduction_tile, threads_per_block, packed_pointwise, combine_batches,
                                    group_spatial_tiles>
                    <<<grid, block>>>(input, filters, bias, result, geometry, batch, Index{0});
                check_hip(hipGetLastError(), "ROCm tiled conv2d kernel launch failed");
            }
        }

        template <bool packed_pointwise>
        void launch_pointwise(
            const float *input, const float *filters, const float *bias, float *result,
            const Conv2dGeometry<std::uint32_t> geometry, const std::uint32_t batch)
        {
            const auto output_pixels = geometry.output_height * geometry.output_width;
            // Combining short planes leaves fewer spatial lanes idle on the last tile of each image.
            if (batch > 1 && output_pixels < 256)
            {
                if (geometry.input_channels >= 256)
                {
                    if constexpr (packed_pointwise)
                    {
                        launch_conv2d_tiles<1, 1, 128, 32, 8, 128, true, true>(
                            input, filters, bias, result, geometry, batch);
                    }
                    else
                    {
                        constexpr std::uint32_t large_input_elements = (32 * 1024 * 1024) / sizeof(float);
                        const auto input_elements = batch * geometry.input_channels *
                                                    geometry.input_height * geometry.input_width;
                        if (geometry.output_channels > 64 && input_elements >= large_input_elements)
                        {
                            launch_conv2d_tiles<1, 1, 64, 64, 16, 256, false, true, true>(
                                input, filters, bias, result, geometry, batch);
                        }
                        else
                        {
                            launch_conv2d_tiles<1, 1, 64, 64, 16, 256, false, true>(
                                input, filters, bias, result, geometry, batch);
                        }
                    }
                }
                else
                {
                    launch_conv2d_tiles<1, 1, 64, 32, 16, 128, packed_pointwise, true>(
                        input, filters, bias, result, geometry, batch);
                }
            }
            else if (packed_pointwise && geometry.input_channels >= 32 && geometry.output_channels >= 64)
            {
                launch_conv2d_tiles<1, 1, 128, 64, 8, 256, packed_pointwise>(
                    input, filters, bias, result, geometry, batch);
            }
            else
            {
                launch_conv2d_tiles<1, 1, 64, 32, 16, 128, packed_pointwise>(
                    input, filters, bias, result, geometry, batch);
            }
        }

        void launch_spatial_conv2d(
            const float *input, const float *filters, const float *bias, float *result,
            const Conv2dGeometry<std::uint32_t> geometry, const std::uint32_t batch)
        {
            const auto output_pixels = geometry.output_height * geometry.output_width;
            if (geometry.filter_height == 3 && geometry.filter_width == 3)
            {
                if (output_pixels <= 64)
                {
                    launch_conv2d_tiles<3, 3, 32, 32, 16>(input, filters, bias, result, geometry, batch);
                }
                else if (geometry.output_channels <= 32)
                {
                    launch_conv2d_tiles<3, 3, 128, 32, 8>(input, filters, bias, result, geometry, batch);
                }
                else if ((batch == 1 && output_pixels <= 4096) ||
                         geometry.stride_height != 1 || geometry.stride_width != 1)
                {
                    launch_conv2d_tiles<3, 3, 64, 64, 16, 256>(input, filters, bias, result, geometry, batch);
                }
                else
                {
                    launch_conv2d_tiles<3, 3, 64, 64, 16>(input, filters, bias, result, geometry, batch);
                }
            }
            else if (geometry.filter_height == 7 && geometry.filter_width == 7)
            {
                if (batch <= 2)
                {
                    launch_conv2d_tiles<7, 7, 64, 64, 16, 256>(input, filters, bias, result, geometry, batch);
                }
                else
                {
                    launch_conv2d_tiles<7, 7, 64, 64, 8>(input, filters, bias, result, geometry, batch);
                }
            }
            else if (geometry.filter_height == 3 && geometry.filter_width == 7)
            {
                launch_conv2d_tiles<3, 7, 64, 96, 16, 256>(input, filters, bias, result, geometry, batch);
            }
            else if (geometry.filter_height == 3 && geometry.filter_width == 1)
            {
                launch_conv2d_tiles<3, 1, 64, 48, 16>(input, filters, bias, result, geometry, batch);
            }
            else
            {
                launch_conv2d_tiles<0, 0, 64, 32, 16>(input, filters, bias, result, geometry, batch);
            }
        }

        template <typename Index>
        Conv2dGeometry<Index> make_geometry(
            const Shape &input, const Shape &filters, const Shape &output, const Conv2dOptions &options)
        {
            return {
                static_cast<Index>(input[2]), static_cast<Index>(input[3]),
                static_cast<Index>(output[2]), static_cast<Index>(output[3]),
                static_cast<Index>(filters[0]), static_cast<Index>(input[1]),
                static_cast<Index>(filters[2]), static_cast<Index>(filters[3]),
                static_cast<Index>(options.stride_h), static_cast<Index>(options.stride_w),
                static_cast<Index>(options.padding_h), static_cast<Index>(options.padding_w)};
        }
    }

    void conv2d_rocm_float32_tiled(
        const Tensor &input,
        const Tensor &kernels,
        const Tensor *bias,
        Tensor &result,
        const Conv2dOptions &options)
    {
        const auto output_elements = result.numel();
        if (output_elements == 0)
        {
            return;
        }

        const auto &input_shape = input.shape();
        const auto &filter_shape = kernels.shape();
        const auto &output_shape = result.shape();
        const auto batch_size = input_shape[0];
        const auto output_channels = filter_shape[0];
        const float *input_data = static_cast<const float *>(input.data());
        const float *filter_data = static_cast<const float *>(kernels.data());
        const float *bias_data = options.use_bias && bias != nullptr ? static_cast<const float *>(bias->data()) : nullptr;
        float *output_data = static_cast<float *>(result.data());

        constexpr auto max_index = std::numeric_limits<std::uint32_t>::max();
        constexpr auto max_tiled_elements = max_index - 128;
        constexpr std::size_t max_yz_grid_size = 65535;
        const bool compact_grid =
            batch_size <= max_yz_grid_size && output_channels <= max_yz_grid_size * 32 &&
            input_shape[1] != 0 && input_shape[2] != 0 && input_shape[3] != 0 &&
            filter_shape[2] != 0 && filter_shape[3] != 0 &&
            input.numel() <= max_tiled_elements && kernels.numel() <= max_tiled_elements &&
            output_elements <= max_tiled_elements &&
            options.stride_h <= max_index && options.stride_w <= max_index &&
            options.padding_h <= max_index / 2 && options.padding_w <= max_index / 2 &&
            input_shape[2] + 2 * options.padding_h <= max_index && input_shape[3] + 2 * options.padding_w <= max_index;

        if (!compact_grid)
        {
            const auto geometry = make_geometry<std::size_t>(input_shape, filter_shape, output_shape, options);
            launch_conv2d_tiles<0, 0, 64, 32, 16, 128, false, true>(
                input_data, filter_data, bias_data, output_data, geometry, batch_size);
            return;
        }

        const auto geometry = make_geometry<std::uint32_t>(input_shape, filter_shape, output_shape, options);
        const auto batch = static_cast<std::uint32_t>(batch_size);
        const auto output_pixels = geometry.output_height * geometry.output_width;
        if (output_elements <= 4096 || output_channels <= 8)
        {
            if (geometry.filter_height == 3 && geometry.filter_width == 3 && output_pixels <= 256)
            {
                launch_conv2d_tiles<3, 3, 32, 8, 8, 64>(
                    input_data, filter_data, bias_data, output_data, geometry, batch);
            }
            else if (output_pixels <= 64)
            {
                launch_conv2d_tiles<0, 0, 16, 8, 8, 64>(
                    input_data, filter_data, bias_data, output_data, geometry, batch);
            }
            else
            {
                launch_conv2d_tiles<0, 0, 64, 8, 8, 64>(
                    input_data, filter_data, bias_data, output_data, geometry, batch);
            }
        }
        else if (geometry.filter_height == 1 && geometry.filter_width == 1)
        {
            if (geometry.stride_height == 1 && geometry.stride_width == 1 &&
                geometry.padding_height == 0 && geometry.padding_width == 0)
            {
                launch_pointwise<true>(input_data, filter_data, bias_data, output_data, geometry, batch);
            }
            else
            {
                launch_pointwise<false>(input_data, filter_data, bias_data, output_data, geometry, batch);
            }
        }
        else
        {
            launch_spatial_conv2d(input_data, filter_data, bias_data, output_data, geometry, batch);
        }
    }

}
