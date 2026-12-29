#include <kernels/cuda/conv2d/conv2d_cuda_float32_pointwise.cuh>

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace kl::detail
{
    namespace
    {
        constexpr int pixel_threads = 16;
        constexpr int narrow_pointwise_channels = 16;

        constexpr unsigned divide_up(unsigned size, unsigned tile)
        {
            return size / tile + (size % tile != 0);
        }

        template <int pixels_per_tile, int channels_per_tile, int reduction_tile, int threads_per_block,
                  bool packed_pointwise, bool combine_batches, bool group_spatial_tiles>
        __global__ void conv2d_pointwise_kernel(
            const float *__restrict__ input,
            const float *__restrict__ filters,
            const float *__restrict__ bias,
            float *__restrict__ result,
            PointwiseConv2dGeometry geometry,
            unsigned batch_size)
        {
            constexpr int channel_threads = threads_per_block / pixel_threads;
            constexpr int pixels_per_thread = pixels_per_tile / pixel_threads;
            constexpr int channels_per_thread = channels_per_tile / channel_threads;
            static_assert(pixels_per_tile % pixel_threads == 0 && channels_per_tile % channel_threads == 0);
            static_assert(threads_per_block % pixels_per_tile == 0);
            static_assert(reduction_tile * pixels_per_tile % threads_per_block == 0);
            static_assert(reduction_tile * channels_per_tile % threads_per_block == 0);

            __shared__ float pixels[reduction_tile * pixels_per_tile];
            __shared__ float weights[channels_per_tile][reduction_tile + 1];

            const auto input_pixels = geometry.input_height * geometry.input_width;
            const auto output_pixels = geometry.output_height * geometry.output_width;
            const auto input_image_size = geometry.input_channels * input_pixels;
            const auto output_image_size = geometry.output_channels * output_pixels;
            const auto output_positions = combine_batches ? batch_size * output_pixels : output_pixels;
            unsigned pixel_tile = blockIdx.x;
            unsigned channel_tile = blockIdx.y;
            if constexpr (group_spatial_tiles)
            {
                // Keep a short sweep of spatial tiles in cache as output channels change.
                constexpr unsigned spatial_tiles_per_group = 8;
                const auto tile = blockIdx.y * gridDim.x + blockIdx.x;
                const auto tiles_per_group = spatial_tiles_per_group * gridDim.y;
                const auto first_pixel_tile = tile / tiles_per_group * spatial_tiles_per_group;
                const auto spatial_tiles = min(gridDim.x - first_pixel_tile, spatial_tiles_per_group);
                const auto group_tile = tile % tiles_per_group;
                pixel_tile = first_pixel_tile + group_tile % spatial_tiles;
                channel_tile = group_tile / spatial_tiles;
            }

            if constexpr (!combine_batches)
            {
                input += blockIdx.z * input_image_size;
                result += blockIdx.z * output_image_size;
            }

            const auto pixel_base = pixel_tile * pixels_per_tile;
            const auto channel_base = channel_tile * channels_per_tile;
            const auto lane = threadIdx.y * pixel_threads + threadIdx.x;
            const auto loaded_position = pixel_base + lane % pixels_per_tile;
            const auto loaded_pixel = combine_batches ? loaded_position % output_pixels : loaded_position;
            const auto input_batch_offset = combine_batches
                ? loaded_position / output_pixels * input_image_size
                : 0U;
            unsigned input_row = 0;
            unsigned input_col = 0;
            if constexpr (!packed_pointwise)
            {
                const auto output_row = loaded_pixel / geometry.output_width;
                const auto output_col = loaded_pixel % geometry.output_width;
                input_row = output_row * geometry.stride_height - geometry.padding_height;
                input_col = output_col * geometry.stride_width - geometry.padding_width;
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

            for (unsigned base = 0; base < geometry.input_channels; base += reduction_tile)
            {
#pragma unroll
                for (int offset = 0; offset < reduction_tile * pixels_per_tile; offset += threads_per_block)
                {
                    const auto element = lane + offset;
                    const auto local_feature = element / pixels_per_tile;
                    const auto feature = base + local_feature;
                    float value = 0.0F;
                    if (feature < geometry.input_channels && loaded_position < output_positions)
                    {
                        if constexpr (packed_pointwise)
                        {
                            value = input[input_batch_offset + feature * input_pixels + loaded_pixel];
                        }
                        else if (input_row < geometry.input_height && input_col < geometry.input_width)
                        {
                            const auto index = (feature * geometry.input_height + input_row) * geometry.input_width +
                                               input_col;
                            value = input[input_batch_offset + index];
                        }
                    }
                    pixels[local_feature * pixels_per_tile + element % pixels_per_tile] = value;
                }

#pragma unroll
                for (int offset = 0; offset < channels_per_tile * reduction_tile; offset += threads_per_block)
                {
                    const auto element = lane + offset;
                    const auto local_channel = element / reduction_tile;
                    const auto feature = base + element % reduction_tile;
                    const auto channel = channel_base + local_channel;
                    weights[local_channel][element % reduction_tile] =
                        feature < geometry.input_channels && channel < geometry.output_channels
                            ? filters[channel * geometry.input_channels + feature]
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
                        values[pixel] = pixels[feature * pixels_per_tile + threadIdx.x + pixel * pixel_threads];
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
                            // A pointwise output outside the image has no filter taps.
                            if ((geometry.padding_height != 0 || geometry.padding_width != 0) && isnan(value))
                            {
                                const auto output_pixel = position - image * output_pixels;
                                const auto row = output_pixel / geometry.output_width * geometry.stride_height -
                                                 geometry.padding_height;
                                const auto col = output_pixel % geometry.output_width * geometry.stride_width -
                                                 geometry.padding_width;
                                if (row >= geometry.input_height || col >= geometry.input_width)
                                {
                                    value = initial[channel];
                                }
                            }
                        }
                        result[output_index] = value;
                    }
                }
            }
        }

        template <int pixels_per_tile, int channels_per_tile, int reduction_tile, int threads_per_block,
                  bool packed_pointwise = false, bool combine_batches = false, bool group_spatial_tiles = false>
        void launch_pointwise_tiles(
            const float *input, const float *filters, const float *bias, float *result,
            const PointwiseConv2dGeometry geometry, const unsigned batch)
        {
            const auto output_pixels = geometry.output_height * geometry.output_width;
            const auto positions = combine_batches ? output_pixels * batch : output_pixels;
            const dim3 block(pixel_threads, threads_per_block / pixel_threads);
            const dim3 grid(divide_up(positions, pixels_per_tile),
                            divide_up(geometry.output_channels, channels_per_tile), combine_batches ? 1U : batch);

            conv2d_pointwise_kernel<pixels_per_tile, channels_per_tile, reduction_tile, threads_per_block,
                                    packed_pointwise, combine_batches, group_spatial_tiles>
                <<<grid, block>>>(input, filters, bias, result, geometry, batch);
            if (const auto error = cudaGetLastError(); error != cudaSuccess)
            {
                throw std::runtime_error(
                    std::string("CUDA pointwise conv2d kernel launch failed: ") + cudaGetErrorString(error));
            }
        }

        template <bool packed_pointwise>
        void launch_pointwise(
            const float *input, const float *filters, const float *bias, float *result,
            const PointwiseConv2dGeometry geometry, const std::uint32_t batch)
        {
            const auto output_pixels = geometry.output_height * geometry.output_width;
            // Combine short planes to fill tiles across image boundaries.
            if (batch > 1 && output_pixels < 256)
            {
                if constexpr (!packed_pointwise)
                {
                    if (geometry.input_channels >= 256)
                    {
                        if (output_pixels * batch <= 512)
                        {
                            launch_pointwise_tiles<64, 32, 16, 64, false, true>(
                                input, filters, bias, result, geometry, batch);
                        }
                        else
                        {
                            constexpr std::uint32_t large_input_elements = (32 * 1024 * 1024) / sizeof(float);
                            const auto input_elements = batch * geometry.input_channels *
                                                        geometry.input_height * geometry.input_width;
                            if (geometry.output_channels > 64 && input_elements >= large_input_elements)
                            {
                                launch_pointwise_tiles<128, 64, 8, 128, false, true, true>(
                                    input, filters, bias, result, geometry, batch);
                            }
                            else
                            {
                                launch_pointwise_tiles<128, 64, 8, 128, false, true>(
                                    input, filters, bias, result, geometry, batch);
                            }
                        }
                        return;
                    }
                }

                if (geometry.input_channels >= 256)
                {
                    launch_pointwise_tiles<64, 32, 16, 64, packed_pointwise, true>(
                        input, filters, bias, result, geometry, batch);
                }
                else if (geometry.output_channels >= 64)
                {
                    launch_pointwise_tiles<128, 64, 8, 128, packed_pointwise, true>(
                        input, filters, bias, result, geometry, batch);
                }
                else
                {
                    launch_pointwise_tiles<64, 32, 16, 128, packed_pointwise, true>(
                        input, filters, bias, result, geometry, batch);
                }
                return;
            }

            if (!packed_pointwise && output_pixels < 64 && geometry.input_channels >= 256)
            {
                launch_pointwise_tiles<16, narrow_pointwise_channels, 16, 64>(
                    input, filters, bias, result, geometry, batch);
            }
            else if (packed_pointwise && geometry.input_channels >= 32 && geometry.output_channels >= 64)
            {
                if (batch <= 8)
                {
                    launch_pointwise_tiles<64, 64, 16, 128, true>(
                        input, filters, bias, result, geometry, batch);
                }
                else
                {
                    launch_pointwise_tiles<128, 64, 8, 128, true>(
                        input, filters, bias, result, geometry, batch);
                }
            }
            else
            {
                launch_pointwise_tiles<64, 32, 16, 128, packed_pointwise>(
                    input, filters, bias, result, geometry, batch);
            }
        }
    }

    void launch_pointwise_conv2d(
        const float *input, const float *filters, const float *bias, float *result,
        const PointwiseConv2dGeometry geometry, const std::uint32_t batch)
    {
        if (geometry.stride_height == 1 && geometry.stride_width == 1 &&
            geometry.padding_height == 0 && geometry.padding_width == 0)
        {
            launch_pointwise<true>(input, filters, bias, result, geometry, batch);
        }
        else
        {
            launch_pointwise<false>(input, filters, bias, result, geometry, batch);
        }
    }
}
