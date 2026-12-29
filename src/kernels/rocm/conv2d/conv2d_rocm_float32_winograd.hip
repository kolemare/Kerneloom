#include <kernels/rocm/conv2d/conv2d_rocm_float32_winograd.hiph>

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace kl::detail
{
    namespace
    {
        constexpr unsigned winograd_tile = 4;
        constexpr unsigned winograd_extent = 6;
        constexpr unsigned winograd_coefficients = winograd_extent * winograd_extent;
        constexpr unsigned reduction_tile = 8;
        constexpr unsigned channels_per_tile = 16;
        constexpr unsigned spatial_lanes = 4;
        constexpr unsigned channel_lanes = 2;
        constexpr unsigned lanes = spatial_lanes * channel_lanes;
        constexpr unsigned threads = winograd_coefficients * lanes;
        __host__ __device__ constexpr unsigned divide_up(unsigned size, unsigned tile)
        {
            return size / tile + (size % tile != 0);
        }

        // Separable F(4,3) transforms from Lavin and Gray, CVPR 2016, section 4.3.
        template <bool filter>
        __device__ __forceinline__ void winograd_transform(
            const float (&values)[winograd_extent], float (&transformed)[winograd_extent])
        {
            const float a = values[0];
            const float b = values[1];
            const float c = values[2];
            if constexpr (filter)
            {
                const float ends = a + c;
                const float distant_ends = fmaf(4.0F, c, a);
                transformed[0] = 0.25F * a;
                transformed[1] = (-1.0F / 6.0F) * (ends + b);
                transformed[2] = (-1.0F / 6.0F) * (ends - b);
                transformed[3] = (1.0F / 24.0F) * fmaf(2.0F, b, distant_ends);
                transformed[4] = (1.0F / 24.0F) * fmaf(-2.0F, b, distant_ends);
                transformed[5] = c;
            }
            else
            {
                const float d = values[3];
                const float e = values[4];
                const float f = values[5];
                const float even_12 = fmaf(-4.0F, c, e);
                const float odd_12 = fmaf(-4.0F, b, d);
                const float even_34 = e - c;
                const float odd_34 = 2.0F * (d - b);
                transformed[0] = fmaf(4.0F, a, fmaf(-5.0F, c, e));
                transformed[1] = even_12 + odd_12;
                transformed[2] = even_12 - odd_12;
                transformed[3] = even_34 + odd_34;
                transformed[4] = even_34 - odd_34;
                transformed[5] = fmaf(4.0F, b, fmaf(-5.0F, d, f));
            }
        }

        __device__ __forceinline__ void winograd_inverse(
            const float (&values)[winograd_extent], float (&transformed)[winograd_tile])
        {
            const float sum_12 = values[1] + values[2];
            const float diff_12 = values[1] - values[2];
            const float sum_34 = values[3] + values[4];
            const float diff_34 = values[3] - values[4];
            transformed[0] = values[0] + sum_12 + sum_34;
            transformed[1] = fmaf(2.0F, diff_34, diff_12);
            transformed[2] = fmaf(4.0F, sum_34, sum_12);
            transformed[3] = fmaf(8.0F, diff_34, diff_12 + values[5]);
        }

        template <bool filter, unsigned entries>
        __device__ __forceinline__ bool stage_winograd_operand(
            const float *source,
            RocmWinogradConv2dGeometry geometry,
            const unsigned feature,
            const unsigned local_feature,
            const unsigned entry,
            const unsigned index,
            const unsigned tile_columns,
            const unsigned tile_count,
            float (&staging)[winograd_coefficients][reduction_tile][entries])
        {
            constexpr unsigned extent = filter ? 3 : winograd_extent;
            bool unsafe = false;
            float rows[extent][winograd_extent]{};
            const bool active = feature < geometry.input_channels &&
                                index < (filter ? geometry.output_channels : tile_count);
            if (active)
            {
                const auto first_row = (index / tile_columns) * winograd_tile - geometry.padding_height;
                const auto first_col = (index % tile_columns) * winograd_tile - geometry.padding_width;
#pragma unroll
                for (unsigned row = 0; row < extent; ++row)
                {
                    float values[winograd_extent]{};
#pragma unroll
                    for (unsigned col = 0; col < extent; ++col)
                    {
                        float value = 0.0F;
                        if constexpr (filter)
                        {
                            value = source[(index * geometry.input_channels + feature) * 9 + row * 3 + col];
                        }
                        else if (first_row + row < geometry.input_height && first_col + col < geometry.input_width)
                        {
                            value = source[(feature * geometry.input_height + first_row + row) *
                                               geometry.input_width + first_col + col];
                        }
                        // Bound the transforms and reduction in FP32 and detect non-finite inputs.
                        unsafe |= !(fabsf(value) <= 0x1p40F);
                        values[col] = value;
                    }
                    winograd_transform<filter>(values, rows[row]);
                }
            }

#pragma unroll
            for (unsigned col = 0; col < winograd_extent; ++col)
            {
                float values[winograd_extent]{};
#pragma unroll
                for (unsigned row = 0; row < extent; ++row)
                {
                    values[row] = rows[row][col];
                }
                float transformed[winograd_extent];
                winograd_transform<filter>(values, transformed);
#pragma unroll
                for (unsigned row = 0; row < winograd_extent; ++row)
                {
                    staging[row * winograd_extent + col][local_feature][entry] = transformed[row];
                }
            }
            return unsafe;
        }

        __device__ __noinline__ void recompute_winograd_tile(
            const float *input,
            const float *filter,
            float *output,
            float bias,
            RocmWinogradConv2dGeometry geometry,
            unsigned first_row,
            unsigned first_col)
        {
            for (unsigned row = 0; row < winograd_tile && first_row + row < geometry.output_height; ++row)
            {
                for (unsigned col = 0; col < winograd_tile && first_col + col < geometry.output_width; ++col)
                {
                    float sum = bias;
                    for (unsigned feature = 0; feature < geometry.input_channels; ++feature)
                    {
                        for (unsigned filter_row = 0; filter_row < 3; ++filter_row)
                        {
                            const auto input_row = first_row + row + filter_row - geometry.padding_height;
                            if (input_row >= geometry.input_height)
                            {
                                continue;
                            }
                            for (unsigned filter_col = 0; filter_col < 3; ++filter_col)
                            {
                                const auto input_col = first_col + col + filter_col - geometry.padding_width;
                                if (input_col < geometry.input_width)
                                {
                                    const auto input_index = (feature * geometry.input_height + input_row) *
                                                             geometry.input_width + input_col;
                                    const auto filter_index = (feature * 3 + filter_row) * 3 + filter_col;
                                    sum = fmaf(input[input_index], filter[filter_index], sum);
                                }
                            }
                        }
                    }
                    output[(first_row + row) * geometry.output_width + first_col + col] = sum;
                }
            }
        }

        struct WinogradTile
        {
            unsigned image;
            unsigned spatial;
        };

        __device__ __forceinline__ WinogradTile locate_tile(
            unsigned spatial_base, unsigned tail_base, unsigned tail_size, unsigned local_tile)
        {
            if (tail_size == 0)
            {
                return {0, spatial_base + local_tile};
            }

            const auto entry = tail_base + local_tile;
            const auto image = entry / tail_size;
            return {image, spatial_base + entry - image * tail_size};
        }

        // Each block shares transformed inputs across output channels and transformed
        // filters across spatial tiles. Each group of lanes owns one coefficient.
        template <unsigned spatial_tiles>
        __global__ void conv2d_winograd_f4_kernel(
            const float *__restrict__ input,
            const float *__restrict__ filters,
            const float *__restrict__ bias,
            float *__restrict__ result,
            RocmWinogradConv2dGeometry geometry,
            unsigned batch_size)
        {
            constexpr unsigned pixels_per_thread = spatial_tiles / spatial_lanes;
            constexpr unsigned channels_per_thread = channels_per_tile / channel_lanes;
            constexpr unsigned input_entries = reduction_tile * spatial_tiles;
            constexpr unsigned weight_entries = reduction_tile * channels_per_tile;
            constexpr unsigned output_entries = spatial_tiles * channels_per_tile;
            union Workspace
            {
                struct
                {
                    float input[winograd_coefficients][reduction_tile][spatial_tiles + 1];
                    float weights[winograd_coefficients][reduction_tile][channels_per_tile + 1];
                } operands;
                // Pad the coefficient stride to spread inverse-transform reads across banks.
                float output[winograd_coefficients][output_entries + 8];
            };
            __shared__ Workspace workspace;

            const auto input_pixels = geometry.input_height * geometry.input_width;
            const auto output_pixels = geometry.output_height * geometry.output_width;
            const auto tile_columns = divide_up(geometry.output_width, winograd_tile);
            const auto tile_rows = divide_up(geometry.output_height, winograd_tile);
            const auto tile_count = tile_columns * tile_rows;
            const auto spatial_base = blockIdx.x * spatial_tiles;
            const auto channel_base = blockIdx.y * channels_per_tile;
            const auto input_image_size = geometry.input_channels * input_pixels;
            const auto output_image_size = geometry.output_channels * output_pixels;

            // Full groups stay within one image. Fill the last group from
            // the remainder of several images so they share one filter transform.
            const auto tail_size = blockIdx.x == tile_count / spatial_tiles ? tile_count % spatial_tiles : 0U;
            const auto tail_base = blockIdx.z * spatial_tiles;
            const auto tail_count = batch_size * tail_size;
            if (tail_size != 0 && tail_base >= tail_count)
            {
                return;
            }
            const auto active_tiles = tail_size == 0 ? spatial_tiles : min(spatial_tiles, tail_count - tail_base);
            const auto first_image = tail_size == 0 ? blockIdx.z : 0U;
            input += first_image * input_image_size;
            result += first_image * output_image_size;

            const auto coefficient = threadIdx.x / lanes;
            const auto channel_lane = threadIdx.x % lanes / spatial_lanes;
            const auto spatial_lane = threadIdx.x % spatial_lanes;
            float sums[channels_per_thread][pixels_per_thread]{};

            for (std::uint32_t base = 0; base < geometry.input_channels; base += reduction_tile)
            {
                bool unsafe = false;
#pragma unroll
                for (unsigned offset = 0; offset < (input_entries + weight_entries); offset += threads)
                {
                    const auto element = threadIdx.x + offset;
                    if (element < input_entries)
                    {
                        const auto entry = element % spatial_tiles;
                        const auto local_feature = element / spatial_tiles;
                        const auto tile = locate_tile(spatial_base, tail_base, tail_size, entry);
                        const bool active = entry < active_tiles;
                        const auto *image = active ? input + tile.image * input_image_size : input;
                        unsafe |= stage_winograd_operand<false>(
                            image, geometry, base + local_feature, local_feature, entry, tile.spatial,
                            tile_columns, active ? tile_count : 0, workspace.operands.input);
                    }
                    else if (element < input_entries + weight_entries)
                    {
                        const auto weight = element - input_entries;
                        const auto entry = weight % channels_per_tile;
                        const auto local_feature = weight / channels_per_tile;
                        unsafe |= stage_winograd_operand<true>(
                            filters, geometry, base + local_feature, local_feature, entry, channel_base + entry,
                            tile_columns, tile_count, workspace.operands.weights);
                    }
                }

                // A transform would spread an Inf or NaN across outputs that may not
                // use it. Recompute this block with direct convolution and omit padded taps.
                if (__syncthreads_or(unsafe))
                {
                    for (unsigned index = threadIdx.x; index < output_entries; index += threads)
                    {
                        const auto channel = channel_base + index / spatial_tiles;
                        const auto local_tile = index % spatial_tiles;
                        if (channel < geometry.output_channels && local_tile < active_tiles)
                        {
                            const auto tile = locate_tile(spatial_base, tail_base, tail_size, local_tile);
                            const float bias_value = bias != nullptr ? bias[channel] : 0.0F;
                            recompute_winograd_tile(
                                input + tile.image * input_image_size, filters + channel * geometry.input_channels * 9,
                                result + tile.image * output_image_size + channel * output_pixels, bias_value, geometry,
                                tile.spatial / tile_columns * winograd_tile, tile.spatial % tile_columns * winograd_tile);
                        }
                    }
                    return;
                }

#pragma unroll
                for (int feature = 0; feature < reduction_tile; ++feature)
                {
                    float values[pixels_per_thread];
#pragma unroll
                    for (unsigned pixel = 0; pixel < pixels_per_thread; ++pixel)
                    {
                        values[pixel] = workspace.operands.input[coefficient][feature][spatial_lane + pixel * spatial_lanes];
                    }
#pragma unroll
                    for (unsigned channel = 0; channel < channels_per_thread; ++channel)
                    {
                        const float weight = workspace.operands.weights[coefficient][feature][channel_lane + channel * channel_lanes];
#pragma unroll
                        for (unsigned pixel = 0; pixel < pixels_per_thread; ++pixel)
                        {
                            sums[channel][pixel] = fmaf(weight, values[pixel], sums[channel][pixel]);
                        }
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (unsigned channel = 0; channel < channels_per_thread; ++channel)
            {
#pragma unroll
                for (unsigned pixel = 0; pixel < pixels_per_thread; ++pixel)
                {
                    const auto index = (channel_lane + channel * channel_lanes) * spatial_tiles +
                                       spatial_lane + pixel * spatial_lanes;
                    workspace.output[coefficient][index] = sums[channel][pixel];
                }
            }
            __syncthreads();

            for (unsigned index = threadIdx.x; index < output_entries; index += threads)
            {
                const auto local_channel = index / spatial_tiles;
                const auto local_tile = index % spatial_tiles;
                const auto channel = channel_base + local_channel;
                if (channel < geometry.output_channels && local_tile < active_tiles)
                {
                    const auto tile = locate_tile(spatial_base, tail_base, tail_size, local_tile);
                    float rows[winograd_extent][winograd_tile];
#pragma unroll
                    for (unsigned row = 0; row < winograd_extent; ++row)
                    {
                        float values[winograd_extent];
#pragma unroll
                        for (unsigned col = 0; col < winograd_extent; ++col)
                        {
                            values[col] = workspace.output[row * winograd_extent + col][index];
                        }
                        winograd_inverse(values, rows[row]);
                    }

                    const auto first_row = tile.spatial / tile_columns * winograd_tile;
                    const auto first_col = tile.spatial % tile_columns * winograd_tile;
                    const float bias_value = bias != nullptr ? bias[channel] : 0.0F;
                    float *output = result + tile.image * output_image_size + channel * output_pixels;
                    float patch[winograd_tile][winograd_tile];
#pragma unroll
                    for (unsigned col = 0; col < winograd_tile; ++col)
                    {
                        float values[winograd_extent];
#pragma unroll
                        for (unsigned row = 0; row < winograd_extent; ++row)
                        {
                            values[row] = rows[row][col];
                        }
                        float transformed[winograd_tile];
                        winograd_inverse(values, transformed);
#pragma unroll
                        for (unsigned row = 0; row < winograd_tile; ++row)
                        {
                            patch[row][col] = transformed[row] + bias_value;
                        }
                    }
                    if (geometry.output_width % winograd_tile == 0 &&
                        reinterpret_cast<std::uintptr_t>(output) % alignof(float4) == 0)
                    {
#pragma unroll
                        for (unsigned row = 0; row < winograd_tile; ++row)
                        {
                            if (first_row + row < geometry.output_height)
                            {
                                const auto position = (first_row + row) * geometry.output_width + first_col;
                                *reinterpret_cast<float4 *>(output + position) = make_float4(
                                    patch[row][0], patch[row][1], patch[row][2], patch[row][3]);
                            }
                        }
                    }
                    else
                    {
#pragma unroll
                        for (unsigned row = 0; row < winograd_tile; ++row)
                        {
#pragma unroll
                            for (unsigned col = 0; col < winograd_tile; ++col)
                            {
                                if (first_row + row < geometry.output_height && first_col + col < geometry.output_width)
                                {
                                    output[(first_row + row) * geometry.output_width + first_col + col] = patch[row][col];
                                }
                            }
                        }
                    }
                }
            }
        }
        template <unsigned spatial_tiles>
        void launch_winograd_tiles(
            const float *input, const float *filters, const float *bias, float *result,
            const RocmWinogradConv2dGeometry geometry, const std::uint32_t batch)
        {
            const auto tiles = divide_up(geometry.output_width, winograd_tile) *
                               divide_up(geometry.output_height, winograd_tile);
            const dim3 grid(divide_up(tiles, spatial_tiles), divide_up(geometry.output_channels, channels_per_tile), batch);
            conv2d_winograd_f4_kernel<spatial_tiles>
                <<<grid, threads>>>(input, filters, bias, result, geometry, batch);
            if (const auto error = hipGetLastError(); error != hipSuccess)
            {
                throw std::runtime_error(
                    std::string("ROCm Winograd conv2d kernel launch failed: ") + hipGetErrorString(error));
            }
        }
    }

    void launch_conv2d_rocm_float32_winograd(
        const float *input, const float *filters, const float *bias, float *result,
        const RocmWinogradConv2dGeometry geometry, const std::uint32_t batch)
    {
        if (batch == 1 && geometry.output_height * geometry.output_width <= 4096)
        {
            // Smaller spatial groups give a single image more workgroups to schedule.
            launch_winograd_tiles<8>(input, filters, bias, result, geometry, batch);
        }
        else
        {
            launch_winograd_tiles<16>(input, filters, bias, result, geometry, batch);
        }
    }
}
