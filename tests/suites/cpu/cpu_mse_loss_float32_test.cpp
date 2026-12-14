#include <cnn/losses/mse_loss.hpp>
#include <ops/backward_mse_loss.hpp>
#include <ops/mse_loss.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace
{
    class MSELossCpuFloat32 : public testing::Test
    {
    protected:
        void SetUp() override
        {
            constexpr std::array predictions{1.0f, -1.0f, 5.0f, 0.0f};
            constexpr std::array targets{-1.0f, 2.0f, 1.0f, -2.0f};
            std::copy(predictions.begin(), predictions.end(), static_cast<float *>(prediction.data()));
            std::copy(targets.begin(), targets.end(), static_cast<float *>(target.data()));
        }

        void expect_gradient(const kl::Tensor &gradient, const std::array<float, 4> &expected)
        {
            ASSERT_EQ(gradient.shape(), prediction.shape());
            const auto *values = static_cast<const float *>(gradient.data());
            for (std::size_t i = 0; i < expected.size(); ++i)
            {
                EXPECT_FLOAT_EQ(values[i], expected[i]) << "gradient element " << i;
            }
        }

        kl::Tensor prediction{kl::Shape{2, 2}};
        kl::Tensor target{kl::Shape{2, 2}};
    };

    TEST_F(MSELossCpuFloat32, FullBatch)
    {
        kl::Tensor result{kl::Shape{1}};
        kl::Tensor gradient{prediction.shape()};
        const auto *loss_value = static_cast<const float *>(result.data());

        kl::mse_loss(prediction, target, result, kl::Reduction::Mean);
        EXPECT_FLOAT_EQ(*loss_value, 8.25f);
        kl::backward_mse_loss(prediction, target, gradient, kl::Reduction::Mean);
        expect_gradient(gradient, {1.0f, -1.5f, 2.0f, 1.0f});

        kl::mse_loss(prediction, target, result, kl::Reduction::Sum);
        EXPECT_FLOAT_EQ(*loss_value, 33.0f);
        kl::backward_mse_loss(prediction, target, gradient, kl::Reduction::Sum);
        expect_gradient(gradient, {4.0f, -6.0f, 8.0f, 4.0f});
    }

    TEST_F(MSELossCpuFloat32, PartialBatch)
    {
        auto *predictions = static_cast<float *>(prediction.data());
        std::fill(predictions + 2, predictions + 4, std::numeric_limits<float>::quiet_NaN());
        constexpr std::size_t valid_sample_count = 1;
        kl::TensorPool pool;

        kl::MSELoss mean_loss{kl::Reduction::Mean};
        const auto &mean = mean_loss.forward(prediction, target, pool, valid_sample_count);
        EXPECT_FLOAT_EQ(*static_cast<const float *>(mean.data()), 6.5f);
        expect_gradient(mean_loss.backward(pool), {2.0f, -3.0f, 0.0f, 0.0f});

        kl::MSELoss sum_loss{kl::Reduction::Sum};
        const auto &sum = sum_loss.forward(prediction, target, pool, valid_sample_count);
        EXPECT_FLOAT_EQ(*static_cast<const float *>(sum.data()), 13.0f);
        expect_gradient(sum_loss.backward(pool), {4.0f, -6.0f, 0.0f, 0.0f});
    }
}
