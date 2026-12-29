#include <gtest/gtest.h>

#ifdef KL_ENABLE_CUDA

#include "common/conv2d_forward_tests.hpp"
#include "suites/cuda/vendor/cudnn_conv2d.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include <kernels/cuda/conv2d/conv2d_cuda_float32_tiled.cuh>

namespace
{
    namespace cases = kl::test::options::conv2d_forward;

    const kl::test::conv2d_forward::Tests<kl::test::CudnnConv2dForwardFloat32, kl::conv2d_cuda_float32_tiled>
        conv2d_tests(kl::Device::cuda(), "CUDA", "cuDNN", "cuDNN Conv + Bias Add");
}

TEST(Conv2dForwardCudaFloat32, MatchesCuDNN_NoBias)
{
    conv2d_tests.compare(false);
}

TEST(Conv2dForwardCudaFloat32, MatchesCuDNN_WithBias)
{
    conv2d_tests.compare(true);
}

TEST(Conv2dForwardCudaFloat32, MatchesCuDNN_WinogradWithSpatialAndChannelTails)
{
    const cases::Shape shape{"Winograd 3x3 With Spatial And Channel Tails", 2, 65, 67,
                             {25, 29}, {3, 3}, {1, 1}, {1, 0}};
    conv2d_tests.compare(shape, false);
    conv2d_tests.compare(shape, true);
}

TEST(Conv2dForwardCudaFloat32, CrossCorrelatesAndBroadcastsBias)
{
    kl::test::conv2d_forward::crossCorrelatesAndBroadcastsBias(kl::Device::cuda());
}

TEST(Conv2dForwardCudaFloat32, MatchesCuDNN_GroupedStridedPointwiseTiles)
{
    const cases::Shape shape{"Large Strided Pointwise With Partial Tile Groups", 96, 1024, 129, {14, 14}, {1, 1}, {2, 2}};
    conv2d_tests.compare(shape, false);
    conv2d_tests.compare(shape, true);
}

TEST(Conv2dForwardCudaFloat32, PointwiseOmitsPaddedTapsWithNonFiniteWeights)
{
    constexpr std::size_t input_size = 23;
    constexpr std::size_t output_size = 13;
    constexpr std::size_t output_channels = 17;
    const auto device = kl::Device::cuda();
    kl::Tensor host_input({2, 2, input_size, input_size});
    kl::Tensor host_weights({output_channels, 2, 1, 1});
    kl::Tensor host_bias({output_channels});
    auto *input_values = static_cast<float *>(host_input.data());
    auto *weight_values = static_cast<float *>(host_weights.data());
    std::fill_n(input_values, host_input.numel() / 2, 1.0F);
    std::fill_n(input_values + host_input.numel() / 2, host_input.numel() / 2, 2.0F);
    std::fill_n(weight_values, host_weights.numel(), 1.0F);
    std::fill_n(static_cast<float *>(host_bias.data()), host_bias.numel(), 3.0F);
    weight_values[0] = std::numeric_limits<float>::infinity();
    weight_values[2] = std::numeric_limits<float>::quiet_NaN();

    const auto input = host_input.to(device);
    const auto weights = host_weights.to(device);
    const auto bias = host_bias.to(device);
    kl::Tensor output({2, output_channels, output_size, output_size}, kl::DType::Float32, device);
    kl::conv2d(input, weights, &bias, output,
               {.stride_h = 2, .stride_w = 2, .padding_h = 1, .padding_w = 1, .use_bias = true});
    kl::synchronize(device);

    const auto host_output = output.to(kl::Device::cpu());
    const auto *values = static_cast<const float *>(host_output.data());
    constexpr auto plane = output_size * output_size;
    for (std::size_t image = 0; image < 2; ++image)
    {
        const auto *image_values = values + image * output_channels * plane;
        EXPECT_EQ(image_values[0], 3.0F);
        EXPECT_EQ(image_values[plane - 1], 3.0F);
        EXPECT_EQ(image_values[output_size + 1], std::numeric_limits<float>::infinity());
        EXPECT_EQ(image_values[plane], 3.0F);
        EXPECT_TRUE(std::isnan(image_values[plane + output_size + 1]));
        EXPECT_EQ(image_values[2 * plane + output_size + 1], image == 0 ? 5.0F : 7.0F);
    }
}

TEST(Conv2dForwardCudaFloat32, HandlesWidePaddingAndStride)
{
    kl::test::conv2d_forward::handlesWidePaddingAndStride(kl::Device::cuda());
}

TEST(Conv2dForwardCudaFloat32, OmitsPaddedTapsWithInfiniteWeights)
{
    kl::test::conv2d_forward::omitsPaddedTapsWithInfiniteWeights(kl::Device::cuda());
}

TEST(Conv2dForwardCudaFloat32, WinogradOmitsPaddedTapsWithInfiniteWeights)
{
    kl::test::conv2d_forward::omitsPaddedTapsWithInfiniteWeights(kl::Device::cuda(), 32, 64, 9);
}

TEST(Conv2dForwardCudaFloat32, RejectsInvalidGeometry)
{
    kl::test::conv2d_forward::rejectsInvalidGeometry(kl::Device::cuda());
}

TEST(Conv2dForwardCudaFloat32, RejectsInvalidTensorMetadata)
{
    kl::test::conv2d_forward::rejectsInvalidTensorMetadata(kl::Device::cuda());
}

TEST(Conv2dForwardCudaFloat32, BenchmarkAgainstCuDNN_NoBias)
{
    conv2d_tests.benchmark(cases::benchmark_shapes, false);
}

TEST(Conv2dForwardCudaFloat32, BenchmarkAgainstCuDNN_WithBias)
{
    conv2d_tests.benchmark(cases::benchmark_shapes, true);
}

TEST(Conv2dForwardCudaFloat32, BenchmarkVramStressAgainstCuDNN_NoBias)
{
    conv2d_tests.benchmark(cases::vram_stress_shapes, false);
}

TEST(Conv2dForwardCudaFloat32, BenchmarkVramStressAgainstCuDNN_WithBias)
{
    conv2d_tests.benchmark(cases::vram_stress_shapes, true);
}

#endif // KL_ENABLE_CUDA
