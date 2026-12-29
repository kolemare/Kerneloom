#include <ops/add.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

TEST(AddCpuFloat32, SupportsSeparateOutputAndAliasedInputs)
{
    const kl::Shape shape{1, 1, 2, 3};
    kl::Tensor lhs(shape, kl::DType::Float32, kl::Device::cpu(), kl::Layout::NCHW);
    kl::Tensor rhs(shape, kl::DType::Float32, kl::Device::cpu(), kl::Layout::NCHW);
    kl::Tensor output(shape, kl::DType::Float32, kl::Device::cpu(), kl::Layout::NCHW);
    auto *left = static_cast<float *>(lhs.data());
    auto *right = static_cast<float *>(rhs.data());
    const auto *result = static_cast<const float *>(output.data());
    const float left_values[]{1.0f, -2.0f, 3.5f, 0.0f, 7.0f, -4.0f};
    const float right_values[]{4.0f, 2.0f, -1.5f, -8.0f, 0.0f, -2.0f};
    std::copy_n(left_values, lhs.numel(), left);
    std::copy_n(right_values, rhs.numel(), right);

    kl::add(lhs, rhs, output);
    for (std::size_t i = 0; i < output.numel(); ++i)
    {
        EXPECT_FLOAT_EQ(result[i], left_values[i] + right_values[i]);
        EXPECT_FLOAT_EQ(left[i], left_values[i]);
        EXPECT_FLOAT_EQ(right[i], right_values[i]);
    }

    kl::add(lhs, rhs, lhs);
    kl::add(lhs, rhs, rhs);
    kl::add(lhs, lhs, lhs);
    for (std::size_t i = 0; i < output.numel(); ++i)
    {
        const float sum = left_values[i] + right_values[i];
        EXPECT_FLOAT_EQ(left[i], 2.0f * sum);
        EXPECT_FLOAT_EQ(right[i], sum + right_values[i]);
    }
}

TEST(AddCpuFloat32, RejectsIncompatibleTensors)
{
    kl::Tensor input({2, 3});
    kl::Tensor other_shape({3, 2});
    kl::Tensor other_dtype({2, 3}, kl::DType::Float64);
    kl::Tensor other_storage(
        {2, 3}, kl::DType::Float32, kl::Device::cpu(), kl::Layout::Unknown, kl::Storage::ColumnMajor);

    EXPECT_THROW(kl::add(input, other_shape, input), std::invalid_argument);
    EXPECT_THROW(kl::add(input, input, other_shape), std::invalid_argument);
    EXPECT_THROW(kl::add(input, other_dtype, input), std::invalid_argument);
    EXPECT_THROW(kl::add(input, input, other_storage), std::invalid_argument);
}
