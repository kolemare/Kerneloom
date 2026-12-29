#include <kernels/rocm/normalization/batchnorm2d_rocm_float32.hiph>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace kl
{
    namespace
    {
        constexpr unsigned block_size = 256;
        // Explicit shuffle width keeps each subgroup independent on wave32 and wave64.
        constexpr unsigned subgroup_size = 32;
        constexpr unsigned subgroups_per_block = block_size / subgroup_size;
        constexpr std::size_t max_blocks = 65535;
        constexpr std::size_t inference_tile = 128;

        struct BatchGeometry
        {
            std::size_t batches;
            std::size_t channels;
            std::size_t spatial;

            // position indexes a single channel across all images.
            __device__ std::size_t offset(std::size_t channel, std::size_t position) const
            {
                return (position / spatial * channels + channel) * spatial + position % spatial;
            }
        };

        BatchGeometry geometry_of(const Tensor &tensor)
        {
            const auto &shape = tensor.shape();
            return {shape[0], shape[1], shape[2] * shape[3]};
        }

        unsigned blocks_for(std::size_t work, std::size_t work_per_block)
        {
            return static_cast<unsigned>(std::min(max_blocks, work / work_per_block + (work % work_per_block != 0)));
        }

        void check_launch(const char *message)
        {
            if (const auto error = hipGetLastError(); error != hipSuccess)
            {
                throw std::runtime_error(std::string(message) + ": " + hipGetErrorString(error));
            }
        }

        __device__ double subgroup_sum(double value)
        {
            for (unsigned delta = subgroup_size / 2; delta != 0; delta /= 2)
            {
                value += __shfl_down(value, delta, subgroup_size);
            }
            return value;
        }

        // Only thread zero consumes the block sum. Callers synchronize before reusing scratch.
        __device__ double block_sum(double value, double *scratch)
        {
            const auto lane = threadIdx.x % subgroup_size;
            const auto subgroup = threadIdx.x / subgroup_size;
            value = subgroup_sum(value);
            if (lane == 0)
            {
                scratch[subgroup] = value;
            }
            __syncthreads();
            if (subgroup == 0)
            {
                return subgroup_sum(lane < subgroups_per_block ? scratch[lane] : 0.0);
            }
            return 0.0;
        }

        __global__ void batchnorm2d_inference_kernel(
            const float *input, const float *scale, const float *bias, const float *running_mean,
            const float *running_variance, float *output, BatchGeometry geometry,
            std::size_t tiles_per_plane, float epsilon)
        {
            const auto lane = threadIdx.x % subgroup_size;
            const auto tiles = geometry.batches * geometry.channels * tiles_per_plane;
            const auto subgroup_stride = static_cast<std::size_t>(gridDim.x) * subgroups_per_block;
            for (std::size_t tile = static_cast<std::size_t>(blockIdx.x) * subgroups_per_block + threadIdx.x / subgroup_size;
                 tile < tiles; tile += subgroup_stride)
            {
                const auto plane = tile / tiles_per_plane;
                const auto channel = plane % geometry.channels;
                // A subgroup shares one affine transform across a spatial tile.
                double factor = 0.0;
                if (lane == 0)
                {
                    factor = scale[channel] / sqrt(static_cast<double>(running_variance[channel]) + epsilon);
                }
                factor = __shfl(factor, 0, subgroup_size);
                const double mean = running_mean[channel];
                const double shift = bias[channel];
                const auto pixel_base = (tile % tiles_per_plane) * inference_tile;
                for (auto pixel = pixel_base + lane;
                     pixel < geometry.spatial && pixel - pixel_base < inference_tile; pixel += subgroup_size)
                {
                    const auto index = plane * geometry.spatial + pixel;
                    output[index] = static_cast<float>((input[index] - mean) * factor + shift);
                }
            }
        }

        __global__ void batchnorm2d_training_kernel(
            const float *input, const float *scale, const float *bias, float *running_mean, float *running_variance,
            double *saved_mean, double *saved_inverse_std, float *output, BatchGeometry geometry,
            std::size_t valid_count, BatchNorm2dOptions options, bool update_running_statistics)
        {
            __shared__ double scratch[subgroups_per_block];
            __shared__ double mean;
            __shared__ double inverse_std;

            const auto count = geometry.batches * geometry.spatial;
            const double inverse_count = 1.0 / static_cast<double>(valid_count);
            for (std::size_t channel = blockIdx.x; channel < geometry.channels; channel += gridDim.x)
            {
                double sum = 0.0;
                for (std::size_t i = threadIdx.x; i < valid_count; i += block_size)
                {
                    sum += input[geometry.offset(channel, i)];
                }
                const double total = block_sum(sum, scratch);
                if (threadIdx.x == 0)
                {
                    mean = total * inverse_count;
                    saved_mean[channel] = mean;
                }
                __syncthreads();

                double squared_deviation = 0.0;
                for (std::size_t i = threadIdx.x; i < valid_count; i += block_size)
                {
                    const double centered = input[geometry.offset(channel, i)] - mean;
                    squared_deviation += centered * centered;
                }
                const double m2 = block_sum(squared_deviation, scratch);
                if (threadIdx.x == 0)
                {
                    inverse_std = 1.0 / sqrt(m2 * inverse_count + options.epsilon);
                    saved_inverse_std[channel] = inverse_std;
                    if (update_running_statistics && options.momentum > 0.0f)
                    {
                        const double momentum = options.momentum;
                        const double unbiased_variance = m2 / static_cast<double>(valid_count - 1);
                        running_mean[channel] =
                            static_cast<float>((1.0 - momentum) * running_mean[channel] + momentum * mean);
                        running_variance[channel] =
                            static_cast<float>((1.0 - momentum) * running_variance[channel] + momentum * unbiased_variance);
                    }
                }
                __syncthreads();

                const double factor = scale[channel] * inverse_std;
                const double shift = bias[channel];
                for (std::size_t i = threadIdx.x; i < count; i += block_size)
                {
                    const auto index = geometry.offset(channel, i);
                    output[index] = i < valid_count ? static_cast<float>((input[index] - mean) * factor + shift) : 0.0f;
                }
                __syncthreads();
            }
        }

        __global__ void backward_batchnorm2d_kernel(
            const float *input, const float *scale, const float *grad_output,
            const double *saved_mean, const double *saved_inverse_std,
            float *grad_input, float *grad_scale, float *grad_bias,
            BatchGeometry geometry, std::size_t valid_count)
        {
            __shared__ double bias_scratch[subgroups_per_block];
            __shared__ double scale_scratch[subgroups_per_block];
            __shared__ double mean_grad;
            __shared__ double mean_grad_normalized;

            const auto count = geometry.batches * geometry.spatial;
            const double inverse_count = 1.0 / static_cast<double>(valid_count);
            for (std::size_t channel = blockIdx.x; channel < geometry.channels; channel += gridDim.x)
            {
                const double mean = saved_mean[channel];
                const double inverse_std = saved_inverse_std[channel];
                double grad_sum = 0.0;
                double grad_normalized_sum = 0.0;
                for (std::size_t i = threadIdx.x; i < valid_count; i += block_size)
                {
                    const auto index = geometry.offset(channel, i);
                    const double upstream = grad_output[index];
                    const double normalized = (input[index] - mean) * inverse_std;
                    grad_sum += upstream;
                    grad_normalized_sum += upstream * normalized;
                }
                const double bias_gradient = block_sum(grad_sum, bias_scratch);
                const double scale_gradient = block_sum(grad_normalized_sum, scale_scratch);
                if (threadIdx.x == 0)
                {
                    grad_bias[channel] = static_cast<float>(bias_gradient);
                    grad_scale[channel] = static_cast<float>(scale_gradient);
                    mean_grad = bias_gradient * inverse_count;
                    mean_grad_normalized = scale_gradient * inverse_count;
                }
                __syncthreads();

                const double factor = scale[channel] * inverse_std;
                for (std::size_t i = threadIdx.x; i < count; i += block_size)
                {
                    const auto index = geometry.offset(channel, i);
                    float value = 0.0f;
                    if (i < valid_count)
                    {
                        const double normalized = (input[index] - mean) * inverse_std;
                        value = static_cast<float>(
                            factor * (grad_output[index] - mean_grad - normalized * mean_grad_normalized));
                    }
                    grad_input[index] = value;
                }
                __syncthreads();
            }
        }
    }

    void batchnorm2d_rocm_float32(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, Tensor &output, float epsilon)
    {
        const auto geometry = geometry_of(input);
        const auto tiles_per_plane = geometry.spatial / inference_tile + (geometry.spatial % inference_tile != 0);
        const auto blocks = blocks_for(geometry.batches * geometry.channels * tiles_per_plane, subgroups_per_block);
        batchnorm2d_inference_kernel<<<blocks, block_size>>>(
            static_cast<const float *>(input.data()), static_cast<const float *>(scale.data()),
            static_cast<const float *>(bias.data()), static_cast<const float *>(running_mean.data()),
            static_cast<const float *>(running_variance.data()), static_cast<float *>(output.data()),
            geometry, tiles_per_plane, epsilon);
        check_launch("ROCm BatchNorm2d inference kernel launch failed");
    }

    void batchnorm2d_training_rocm_float32(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        Tensor &running_mean, Tensor &running_variance, Tensor &saved_mean, Tensor &saved_inverse_std,
        Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options, bool update_running_statistics)
    {
        const auto geometry = geometry_of(input);
        batchnorm2d_training_kernel<<<blocks_for(geometry.channels, 1), block_size>>>(
            static_cast<const float *>(input.data()), static_cast<const float *>(scale.data()),
            static_cast<const float *>(bias.data()), static_cast<float *>(running_mean.data()),
            static_cast<float *>(running_variance.data()), static_cast<double *>(saved_mean.data()),
            static_cast<double *>(saved_inverse_std.data()), static_cast<float *>(output.data()),
            geometry, valid_samples * geometry.spatial, options, update_running_statistics);
        check_launch("ROCm BatchNorm2d training kernel launch failed");
    }

    void backward_batchnorm2d_rocm_float32(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        Tensor &grad_input, Tensor &grad_scale, Tensor &grad_bias, std::size_t valid_samples)
    {
        const auto geometry = geometry_of(input);
        backward_batchnorm2d_kernel<<<blocks_for(geometry.channels, 1), block_size>>>(
            static_cast<const float *>(input.data()), static_cast<const float *>(scale.data()),
            static_cast<const float *>(grad_output.data()), static_cast<const double *>(saved_mean.data()),
            static_cast<const double *>(saved_inverse_std.data()), static_cast<float *>(grad_input.data()),
            static_cast<float *>(grad_scale.data()), static_cast<float *>(grad_bias.data()),
            geometry, valid_samples * geometry.spatial);
        check_launch("ROCm BatchNorm2d backward kernel launch failed");
    }

}
