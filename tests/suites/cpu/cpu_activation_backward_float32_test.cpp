#include <cnn/layers/activation_layer.hpp>
#include <cnn/network/sequential.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <stdexcept>

namespace
{
    class ActivationBackwardCpuFloat32 : public testing::TestWithParam<bool>
    {
    };

    TEST_P(ActivationBackwardCpuFloat32, ConsecutiveActivationsMatchFiniteDifferences)
    {
        const kl::Shape input_shape{1, 1, 1, 3};
        kl::Sequential model(1, 1, 1, 3);
        model.addActivationLayer(kl::ActivationType::Tanh);
        if (GetParam())
        {
            model.addFlattenLayer();
        }
        model.addActivationLayer(kl::ActivationType::Sigmoid);

        constexpr std::array input_values{0.0f, -0.8f, 0.7f};
        constexpr std::array output_weights{1.0f, -0.4f, 0.7f};
        constexpr float step = 1.0e-3f;

        const auto evaluate = [&](const std::array<float, 3> &values)
        {
            kl::Tensor input(input_shape, kl::DType::Float32, kl::Device::cpu(), kl::Layout::NCHW);
            std::copy(values.begin(), values.end(), static_cast<float *>(input.data()));
            const auto *output = static_cast<const float *>(model.forward(input).data());
            return std::inner_product(output_weights.begin(), output_weights.end(), output, 0.0);
        };

        model.prepareInference();
        std::array<double, input_values.size()> expected_grad{};
        for (std::size_t i = 0; i < input_values.size(); ++i)
        {
            auto higher = input_values;
            auto lower = input_values;
            higher[i] += step;
            lower[i] -= step;
            expected_grad[i] = (evaluate(higher) - evaluate(lower)) / (higher[i] - lower[i]);
        }
        EXPECT_EQ(model.pooled_tensor_count(), 0u);

        model.prepareTraining();
        for (int pass = 0; pass < 2; ++pass)
        {
            SCOPED_TRACE(pass);
            model.reset();
            kl::Tensor input(input_shape, kl::DType::Float32, kl::Device::cpu(), kl::Layout::NCHW);
            std::copy(input_values.begin(), input_values.end(), static_cast<float *>(input.data()));

            const kl::Tensor &output = model.forward(input);
            kl::Tensor grad_output(output.shape(), output.dtype(), output.device(), output.layout());
            std::copy(output_weights.begin(), output_weights.end(), static_cast<float *>(grad_output.data()));

            const kl::Tensor &grad_input = model.backward(grad_output);
            ASSERT_EQ(grad_input.shape(), input_shape);
            EXPECT_EQ(grad_input.layout(), kl::Layout::NCHW);
            const auto *values = static_cast<const float *>(grad_input.data());
            for (std::size_t i = 0; i < expected_grad.size(); ++i)
            {
                EXPECT_NEAR(values[i], expected_grad[i], 2.0e-4) << "gradient element " << i;
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(WithAndWithoutFlatten, ActivationBackwardCpuFloat32, testing::Bool());

    TEST(ActivationCpuFloat32, InferenceForwardInvalidatesSavedTrainingOutput)
    {
        kl::ActivationLayer layer(kl::ActivationType::Tanh);
        kl::TensorPool pool;
        kl::Tensor input(kl::Shape{1});
        kl::Tensor grad(kl::Shape{1});
        *static_cast<float *>(input.data()) = 0.5f;
        *static_cast<float *>(grad.data()) = 1.0f;

        layer.prepareTraining();
        layer.forward(input, pool);

        layer.setMode(kl::LayerMode::Inference);
        EXPECT_EQ(&layer.forward(input, pool), &input);
        layer.setMode(kl::LayerMode::Training);
        EXPECT_THROW(layer.backward(grad, pool), std::runtime_error);
    }
}
