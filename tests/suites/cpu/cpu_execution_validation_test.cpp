#include <cnn/layers/avgpool2d_layer.hpp>
#include <cnn/layers/conv2d_layer.hpp>
#include <cnn/layers/linear_layer.hpp>
#include <cnn/layers/maxpool2d_layer.hpp>
#include <cnn/losses/binary_cross_entropy_loss.hpp>
#include <cnn/losses/categorical_cross_entropy_loss.hpp>
#include <cnn/losses/mse_loss.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace
{
    TEST(ExecutionValidationCpu, LossWrappersCheckForwardAndBackward)
    {
        kl::TensorPool pool;
        kl::Tensor prediction(kl::Shape{1, 2});
        auto *probabilities = static_cast<float *>(prediction.data());
        probabilities[0] = 0.25f;
        probabilities[1] = 0.75f;

        kl::Tensor target(kl::Shape{1, 2});
        auto *target_values = static_cast<float *>(target.data());
        target_values[0] = 0.0f;
        target_values[1] = 1.0f;

        kl::MSELoss mse;
        kl::BinaryCrossEntropyLoss binary_cross_entropy;
        for (auto *loss : std::array<kl::Loss *, 2>{&mse, &binary_cross_entropy})
        {
            ASSERT_NO_THROW(loss->forward(prediction, target, pool));
            target.reshape_inplace({2, 1});
            EXPECT_THROW(loss->backward(pool), std::runtime_error);
            EXPECT_THROW(loss->forward(prediction, target, pool), std::runtime_error);
            EXPECT_THROW(loss->backward(pool), std::runtime_error);
            target.reshape_inplace({1, 2});
            ASSERT_NO_THROW(loss->forward(prediction, target, pool));
            EXPECT_NO_THROW(loss->backward(pool));
        }

        kl::CategoricalCrossEntropyLoss categorical_cross_entropy;
        kl::Tensor label(kl::Shape{1}, kl::DType::Int32);
        *static_cast<std::int32_t *>(label.data()) = 1;
        ASSERT_NO_THROW(categorical_cross_entropy.forward(prediction, label, pool, 1));
        label.reshape_inplace({1, 1});
        EXPECT_THROW(categorical_cross_entropy.backward(pool), std::runtime_error);
        EXPECT_THROW(categorical_cross_entropy.forward(prediction, label, pool, 1), std::runtime_error);
        EXPECT_THROW(categorical_cross_entropy.backward(pool), std::runtime_error);
        label.reshape_inplace({1});
        ASSERT_NO_THROW(categorical_cross_entropy.forward(prediction, label, pool, 1));
        EXPECT_NO_THROW(categorical_cross_entropy.backward(pool));
    }

    TEST(ExecutionValidationCpu, LinearRechecksParametersAndGradient)
    {
        kl::TensorPool pool;
        const auto device = kl::Device::cpu();
        const auto dtype = kl::DType::Float32;
        kl::LinearLayer layer(2, 2, dtype, device, false);
        layer.initializeWeights(kl::InitializerType::Ones);

        kl::Tensor input(kl::Shape{1, 2});
        std::fill_n(static_cast<float *>(input.data()), input.numel(), 1.0f);
        kl::Tensor gradient(kl::Shape{1, 2});
        std::fill_n(static_cast<float *>(gradient.data()), gradient.numel(), 1.0f);

        ASSERT_NO_THROW(layer.forward(input, pool));
        EXPECT_THROW(layer.backward(gradient, pool), std::runtime_error);
        layer.prepareTraining();
        ASSERT_NO_THROW(layer.forward(input, pool));

        kl::Tensor invalid_gradient(gradient.shape(), dtype, device, kl::Layout::Unknown, kl::Storage::ColumnMajor);
        EXPECT_THROW(layer.backward(invalid_gradient, pool), std::runtime_error);
        EXPECT_NO_THROW(layer.backward(gradient, pool));

        layer.weights() = kl::Tensor(kl::Shape{2, 2}, dtype, device, kl::Layout::Unknown, kl::Storage::ColumnMajor);
        EXPECT_THROW(layer.forward(input, pool), std::runtime_error);
        EXPECT_THROW(layer.forward(input, pool), std::runtime_error);
        EXPECT_THROW(layer.backward(gradient, pool), std::runtime_error);
    }

    TEST(ExecutionValidationCpu, SpatialLayersRecheckForwardAndBackward)
    {
        kl::TensorPool pool;
        const kl::Shape input_shape{1, 1, 2, 2};
        const auto device = kl::Device::cpu();
        const auto dtype = kl::DType::Float32;
        const auto layout = kl::Layout::NCHW;
        kl::Tensor input(input_shape, dtype, device, layout);
        std::fill_n(static_cast<float *>(input.data()), input.numel(), 1.0f);
        kl::Tensor invalid_input(input_shape, dtype, device, layout, kl::Storage::ColumnMajor);

        kl::Conv2dLayer convolution(1, 1, 1, 1, dtype, device);
        convolution.initializeWeights(kl::InitializerType::Ones);
        kl::AvgPool2dLayer avg_pool;
        kl::MaxPool2dLayer max_pool;

        for (auto *layer : std::array<kl::Layer *, 3>{&convolution, &avg_pool, &max_pool})
        {
            layer->prepareTraining();
            EXPECT_THROW(layer->forward(invalid_input, pool), std::runtime_error);
            EXPECT_THROW(layer->forward(invalid_input, pool), std::runtime_error);

            ASSERT_NO_THROW(layer->forward(input, pool));
            const auto &output = layer->forward(input, pool);
            kl::Tensor gradient(output.shape(), dtype, device, layout);
            std::fill_n(static_cast<float *>(gradient.data()), gradient.numel(), 1.0f);
            kl::Tensor invalid_gradient(output.shape(), dtype, device, layout, kl::Storage::ColumnMajor);
            EXPECT_THROW(layer->backward(invalid_gradient, pool), std::runtime_error);
            EXPECT_NO_THROW(layer->backward(gradient, pool));
        }
    }

    TEST(ExecutionValidationCpu, InvalidSpatialOptionsFailBeforeAllocation)
    {
        kl::TensorPool pool;
        kl::Tensor input(kl::Shape{1, 1, 2, 2}, kl::DType::Float32, kl::Device::cpu(), kl::Layout::NCHW);
        kl::Pooling2dOptions options;
        options.stride_h = 0;
        kl::AvgPool2dLayer pool_layer(options);

        EXPECT_THROW(pool_layer.forward(input, pool), std::runtime_error);
        EXPECT_EQ(pool.tensor_count(), 0u);
    }
}
