#include <kernels/cpu/normalization/batchnorm2d_cpu_float32.hpp>

#include <backend/cpu/cpu_parallel.hpp>

#include <algorithm>
#include <cmath>

namespace kl
{
    namespace
    {
        void normalize_channel(
            const float *input, float *output, std::size_t channel, std::size_t image_size,
            std::size_t spatial_size, std::size_t batches, double mean, double scale, double bias)
        {
            for (std::size_t n = 0; n < batches; ++n)
            {
                const auto offset = n * image_size + channel * spatial_size;
                for (std::size_t i = offset; i < offset + spatial_size; ++i)
                {
                    output[i] = static_cast<float>((input[i] - mean) * scale + bias);
                }
            }
        }
    }

    void batchnorm2d_cpu_float32(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, Tensor &output, float epsilon)
    {
        const auto &shape = input.shape();
        const auto channels = shape[1];
        const auto spatial_size = shape[2] * shape[3];
        const auto image_size = channels * spatial_size;
        const auto *input_values = static_cast<const float *>(input.data());
        const auto *scales = static_cast<const float *>(scale.data());
        const auto *biases = static_cast<const float *>(bias.data());
        const auto *means = static_cast<const float *>(running_mean.data());
        const auto *variances = static_cast<const float *>(running_variance.data());
        auto *output_values = static_cast<float *>(output.data());

        cpu_parallel_for(0, channels, [&](std::size_t begin, std::size_t end)
        {
            for (std::size_t c = begin; c < end; ++c)
            {
                const double inverse_std = 1.0 / std::sqrt(static_cast<double>(variances[c]) + epsilon);
                normalize_channel(input_values, output_values, c, image_size, spatial_size,
                                  shape[0], means[c], scales[c] * inverse_std, biases[c]);
            }
        });
    }

    void batchnorm2d_training_cpu_float32(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        Tensor &running_mean, Tensor &running_variance, Tensor &saved_mean, Tensor &saved_inverse_std,
        Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options, bool update_running_statistics)
    {
        const auto &shape = input.shape();
        const auto channels = shape[1];
        const auto spatial_size = shape[2] * shape[3];
        const auto image_size = channels * spatial_size;
        const auto count = valid_samples * spatial_size;
        const auto *input_values = static_cast<const float *>(input.data());
        const auto *scales = static_cast<const float *>(scale.data());
        const auto *biases = static_cast<const float *>(bias.data());
        auto *means = static_cast<float *>(running_mean.data());
        auto *variances = static_cast<float *>(running_variance.data());
        auto *batch_means = static_cast<double *>(saved_mean.data());
        auto *batch_inverse_std = static_cast<double *>(saved_inverse_std.data());
        auto *output_values = static_cast<float *>(output.data());

        cpu_parallel_for(0, channels, [&](std::size_t begin, std::size_t end)
        {
            for (std::size_t c = begin; c < end; ++c)
            {
                double sum = 0.0;
                for (std::size_t n = 0; n < valid_samples; ++n)
                {
                    const auto offset = n * image_size + c * spatial_size;
                    for (std::size_t i = offset; i < offset + spatial_size; ++i)
                    {
                        sum += input_values[i];
                    }
                }
                const double mean = sum / static_cast<double>(count);

                double squared_deviation = 0.0;
                for (std::size_t n = 0; n < valid_samples; ++n)
                {
                    const auto offset = n * image_size + c * spatial_size;
                    for (std::size_t i = offset; i < offset + spatial_size; ++i)
                    {
                        const double centered = input_values[i] - mean;
                        squared_deviation += centered * centered;
                    }
                }
                const double variance = squared_deviation / static_cast<double>(count);
                const double inverse_std = 1.0 / std::sqrt(variance + options.epsilon);
                batch_means[c] = mean;
                batch_inverse_std[c] = inverse_std;

                if (update_running_statistics && options.momentum > 0.0f)
                {
                    // Normalize with population variance and track the unbiased estimate.
                    const auto unbiased_variance = squared_deviation / static_cast<double>(count - 1);
                    const double momentum = options.momentum;
                    means[c] = static_cast<float>((1.0 - momentum) * means[c] + momentum * mean);
                    variances[c] = static_cast<float>((1.0 - momentum) * variances[c] + momentum * unbiased_variance);
                }

                normalize_channel(input_values, output_values, c, image_size, spatial_size,
                                  valid_samples, mean, scales[c] * inverse_std, biases[c]);
            }
        });
        std::fill(output_values + valid_samples * image_size, output_values + input.numel(), 0.0f);
    }

    void backward_batchnorm2d_cpu_float32(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        Tensor &grad_input, Tensor &grad_scale, Tensor &grad_bias, std::size_t valid_samples)
    {
        const auto &shape = input.shape();
        const auto channels = shape[1];
        const auto spatial_size = shape[2] * shape[3];
        const auto image_size = channels * spatial_size;
        const double inverse_count = 1.0 / static_cast<double>(valid_samples * spatial_size);
        const auto *input_values = static_cast<const float *>(input.data());
        const auto *scales = static_cast<const float *>(scale.data());
        const auto *upstream = static_cast<const float *>(grad_output.data());
        const auto *means = static_cast<const double *>(saved_mean.data());
        const auto *inverse_std = static_cast<const double *>(saved_inverse_std.data());
        auto *input_grads = static_cast<float *>(grad_input.data());
        auto *scale_grads = static_cast<float *>(grad_scale.data());
        auto *bias_grads = static_cast<float *>(grad_bias.data());

        cpu_parallel_for(0, channels, [&](std::size_t begin, std::size_t end)
        {
            for (std::size_t c = begin; c < end; ++c)
            {
                double sum_grad = 0.0;
                double sum_grad_normalized = 0.0;
                for (std::size_t n = 0; n < valid_samples; ++n)
                {
                    const auto offset = n * image_size + c * spatial_size;
                    for (std::size_t i = offset; i < offset + spatial_size; ++i)
                    {
                        const double normalized = (input_values[i] - means[c]) * inverse_std[c];
                        sum_grad += upstream[i];
                        sum_grad_normalized += upstream[i] * normalized;
                    }
                }

                bias_grads[c] = static_cast<float>(sum_grad);
                scale_grads[c] = static_cast<float>(sum_grad_normalized);
                const double mean_grad = sum_grad * inverse_count;
                const double mean_grad_normalized = sum_grad_normalized * inverse_count;
                const double input_factor = scales[c] * inverse_std[c];
                for (std::size_t n = 0; n < valid_samples; ++n)
                {
                    const auto offset = n * image_size + c * spatial_size;
                    for (std::size_t i = offset; i < offset + spatial_size; ++i)
                    {
                        const double normalized = (input_values[i] - means[c]) * inverse_std[c];
                        input_grads[i] = static_cast<float>(
                            input_factor * (upstream[i] - mean_grad - normalized * mean_grad_normalized));
                    }
                }
            }
        });
        std::fill(input_grads + valid_samples * image_size, input_grads + input.numel(), 0.0f);
    }

}
