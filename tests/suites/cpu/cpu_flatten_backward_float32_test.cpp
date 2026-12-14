#include <cnn/network/sequential.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>

namespace
{
    TEST(FlattenBackwardCpuFloat32, ConvolutionActivationAndFlatten)
    {
        const kl::Shape input_shape{1, 1, 2, 2};
        kl::Sequential model(1, 1, 2, 2);
        model.addConvolutionLayer(1, 1);
        model.addActivationLayer(kl::ActivationType::ReLU);
        model.addFlattenLayer();
        model.addFullyConnectedLayer(1);
        model.initializeWeights(kl::InitializerType::Ones);
        model.initializeBiases(kl::InitializerType::Zeros);
        model.prepareTraining();

        kl::Tensor input(input_shape, kl::DType::Float32, kl::Device::cpu(), kl::Layout::NCHW);
        constexpr std::array input_values{-2.0f, 1.0f, 3.0f, -4.0f};
        std::copy(input_values.begin(), input_values.end(), static_cast<float *>(input.data()));

        kl::Tensor grad_output(kl::Shape{1, 1});
        *static_cast<float *>(grad_output.data()) = 2.0f;
        constexpr std::array expected_grad_input{0.0f, 2.0f, 2.0f, 0.0f};

        for (int pass = 0; pass < 2; ++pass)
        {
            SCOPED_TRACE(pass);
            model.reset();
            const kl::Tensor &output = model.forward(input);
            EXPECT_FLOAT_EQ(*static_cast<const float *>(output.data()), 4.0f);

            const kl::Tensor &grad_input = model.backward(grad_output);
            ASSERT_EQ(grad_input.shape(), input_shape);
            EXPECT_EQ(grad_input.layout(), kl::Layout::NCHW);
            const auto *values = static_cast<const float *>(grad_input.data());
            for (std::size_t i = 0; i < expected_grad_input.size(); ++i)
            {
                EXPECT_FLOAT_EQ(values[i], expected_grad_input[i]);
            }
        }
    }
}
