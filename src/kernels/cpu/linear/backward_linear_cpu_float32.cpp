#include <kernels/cpu/linear/backward_linear_cpu_float32.hpp>

#include <backend/cpu/cpu_parallel.hpp>

#include <cstddef>

namespace kl
{

    namespace
    {

        struct GradInputTask
        {
            const float *grad_output;
            const float *weights;
            float *grad_input;

            std::size_t input_features;
            std::size_t output_features;

            void operator()(std::size_t begin, std::size_t end) const
            {
                for (std::size_t index = begin; index < end; ++index)
                {
                    const std::size_t n = index / input_features;
                    const std::size_t in = index % input_features;

                    float sum = 0.0f;

                    for (std::size_t out = 0; out < output_features; ++out)
                    {
                        sum += grad_output[n * output_features + out] *
                               weights[out * input_features + in];
                    }

                    grad_input[index] = sum;
                }
            }
        };

        struct GradWeightsTask
        {
            const float *input;
            const float *grad_output;
            float *grad_weights;

            std::size_t batch_size;
            std::size_t input_features;
            std::size_t output_features;

            void operator()(std::size_t begin, std::size_t end) const
            {
                for (std::size_t index = begin; index < end; ++index)
                {
                    const std::size_t out = index / input_features;
                    const std::size_t in = index % input_features;

                    float sum = 0.0f;

                    for (std::size_t n = 0; n < batch_size; ++n)
                    {
                        sum += grad_output[n * output_features + out] *
                               input[n * input_features + in];
                    }

                    grad_weights[index] = sum;
                }
            }
        };

        struct GradBiasTask
        {
            const float *grad_output;
            float *grad_bias;

            std::size_t batch_size;
            std::size_t output_features;

            void operator()(std::size_t begin, std::size_t end) const
            {
                for (std::size_t out = begin; out < end; ++out)
                {
                    double sum = 0.0;

                    for (std::size_t n = 0; n < batch_size; ++n)
                    {
                        sum += grad_output[n * output_features + out];
                    }

                    grad_bias[out] = static_cast<float>(sum);
                }
            }
        };

    }

    void backward_linear_grad_input_cpu_float32(
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input)
    {
        const std::size_t input_features = weights.shape()[1];
        const std::size_t output_features = weights.shape()[0];
        GradInputTask task{
            static_cast<const float *>(grad_output.data()),
            static_cast<const float *>(weights.data()),
            static_cast<float *>(grad_input.data()),
            input_features,
            output_features};
        cpu_parallel_for(0, grad_output.shape()[0] * input_features, task);
    }

    void backward_linear_grad_weights_cpu_float32(
        const Tensor &input,
        const Tensor &grad_output,
        Tensor &grad_weights)
    {
        const std::size_t input_features = input.shape()[1];
        const std::size_t output_features = grad_output.shape()[1];
        GradWeightsTask task{
            static_cast<const float *>(input.data()),
            static_cast<const float *>(grad_output.data()),
            static_cast<float *>(grad_weights.data()),
            input.shape()[0],
            input_features,
            output_features};
        cpu_parallel_for(0, output_features * input_features, task);
    }

    void backward_linear_grad_bias_cpu_float32(
        const Tensor &grad_output,
        Tensor &grad_bias)
    {
        const std::size_t output_features = grad_output.shape()[1];
        GradBiasTask task{
            static_cast<const float *>(grad_output.data()),
            static_cast<float *>(grad_bias.data()),
            grad_output.shape()[0],
            output_features};
        cpu_parallel_for(0, output_features, task);
    }

    void backward_linear_cpu_float32(
        const Tensor &input,
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input,
        Tensor &grad_weights,
        Tensor *grad_bias)
    {
        backward_linear_grad_input_cpu_float32(weights, grad_output, grad_input);
        backward_linear_grad_weights_cpu_float32(input, grad_output, grad_weights);
        if (grad_bias)
        {
            backward_linear_grad_bias_cpu_float32(grad_output, *grad_bias);
        }
    }

}
