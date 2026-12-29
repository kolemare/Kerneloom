#include <ops/add.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

TEST(AddRocmFloat32, SupportsSeparateOutputAndAliasedInputs)
{
    const kl::Shape shape{1, 3, 1, 171};
    const auto rocm = kl::Device::rocm();
    const auto cpu = kl::Device::cpu();
    kl::Tensor host_lhs(shape, kl::DType::Float32, cpu, kl::Layout::NCHW);
    kl::Tensor host_rhs(shape, kl::DType::Float32, cpu, kl::Layout::NCHW);
    auto *left = static_cast<float *>(host_lhs.data());
    auto *right = static_cast<float *>(host_rhs.data());

    for (std::size_t i = 0; i < host_lhs.numel(); ++i)
    {
        left[i] = static_cast<float>(i % 17) - 8.0f;
        right[i] = 5.0f - static_cast<float>(i % 11);
    }

    auto lhs = host_lhs.to(rocm);
    auto rhs = host_rhs.to(rocm);
    kl::Tensor output(shape, kl::DType::Float32, rocm, kl::Layout::NCHW);

    kl::add(lhs, rhs, output);
    kl::add_unchecked(lhs, rhs, lhs);
    kl::add(output, rhs, rhs);
    kl::add(output, output, output);

    const auto sum_on_left = lhs.to(cpu);
    const auto sum_on_right = rhs.to(cpu);
    const auto doubled_output = output.to(cpu);
    const auto *left_result = static_cast<const float *>(sum_on_left.data());
    const auto *right_result = static_cast<const float *>(sum_on_right.data());
    const auto *doubled_result = static_cast<const float *>(doubled_output.data());

    for (std::size_t i = 0; i < output.numel(); ++i)
    {
        const float sum = left[i] + right[i];
        EXPECT_FLOAT_EQ(left_result[i], sum);
        EXPECT_FLOAT_EQ(right_result[i], sum + right[i]);
        EXPECT_FLOAT_EQ(doubled_result[i], 2.0f * sum);
    }
}

TEST(AddRocmFloat32, AcceptsEmptyTensors)
{
    kl::Tensor empty({0}, kl::DType::Float32, kl::Device::rocm());

    EXPECT_NO_THROW(kl::add(empty, empty, empty));
}

TEST(AddRocmFloat32, RejectsMixedDevices)
{
    kl::Tensor cpu({0});
    kl::Tensor rocm({0}, kl::DType::Float32, kl::Device::rocm());

    EXPECT_THROW(kl::add(rocm, cpu, rocm), std::invalid_argument);
    EXPECT_THROW(kl::add(rocm, rocm, cpu), std::invalid_argument);
}
