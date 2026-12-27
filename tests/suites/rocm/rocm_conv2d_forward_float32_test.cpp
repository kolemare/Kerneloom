#include <gtest/gtest.h>

#ifdef KL_ENABLE_ROCM

#include "common/conv2d_forward_tests.hpp"
#include "suites/rocm/vendor/miopen_conv2d.hiph"

#include <core/synchronize.hpp>
#include <kernels/rocm/conv2d/conv2d_rocm_float32_tiled.hiph>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace
{
    namespace cases = kl::test::options::conv2d_forward;

    const kl::test::conv2d_forward::Tests<kl::test::MiopenConv2dForwardFloat32, kl::conv2d_rocm_float32_tiled>
        conv2d_tests(kl::Device::rocm(), "ROCm", "MIOpen", "MIOpen Conv + Bias Add");
}

TEST(Conv2dForwardRocmFloat32, MatchesMIOpen_NoBias)
{
    conv2d_tests.compare(false);
}

TEST(Conv2dForwardRocmFloat32, MatchesMIOpen_WithBias)
{
    conv2d_tests.compare(true);
}

TEST(Conv2dForwardRocmFloat32, CrossCorrelatesAndBroadcastsBias)
{
    kl::test::conv2d_forward::crossCorrelatesAndBroadcastsBias(kl::Device::rocm());
}

TEST(Conv2dForwardRocmFloat32, MatchesMIOpen_65536OutputPlanes)
{
    const cases::Shape shape{"Large Batch And Channel Count", 128, 8, 512, {7, 7}, {1, 1}};
    conv2d_tests.compare(shape, true);
}

TEST(Conv2dForwardRocmFloat32, HandlesBatchBeyondGridZ)
{
    const auto device = kl::Device::rocm();
    constexpr auto dtype = kl::DType::Float32;
    const kl::Shape shape{65536, 1, 1, 1};
    const auto input = kl::test::makeRandomTensor(shape, dtype, device);
    const auto filter = kl::test::conv2d_forward::makeHostTensor({1, 1, 1, 1}, {1.0F}).to(device);
    kl::Tensor output(shape, dtype, device);

    kl::conv2d(input, filter, nullptr, output, {});

    EXPECT_TRUE(kl::test::tensorCompare(input, output, 0.0, 0.0, 0.0));
}

TEST(Conv2dForwardRocmFloat32, HandlesWidePaddingAndStride)
{
    const auto device = kl::Device::rocm();
    using kl::test::conv2d_forward::makeHostTensor;
    const auto input = makeHostTensor({1, 1, 2, 2}, {2.0F, 3.0F, 5.0F, 7.0F}).to(device);
    const auto filter = makeHostTensor({1, 1, 1, 1}, {2.0F}).to(device);
    const auto bias = makeHostTensor({1}, {1.0F}).to(device);
    const kl::Shape output_shape{1, 1, 3, 2};
    kl::Tensor output(output_shape, kl::DType::Float32, device);
    const auto expected = makeHostTensor(output_shape, {1.0F, 1.0F, 5.0F, 7.0F, 1.0F, 1.0F});
    constexpr std::size_t step = std::size_t{std::numeric_limits<std::uint32_t>::max()} + 2;

    kl::conv2d(input, filter, &bias, output, {.stride_h = step, .padding_h = step, .use_bias = true});

    EXPECT_TRUE(kl::test::tensorCompare(expected, output, 0.0, 0.0, 0.0));
}

TEST(Conv2dForwardRocmFloat32, MatchesMIOpen_Padded5x5)
{
    const cases::Shape shape{"Odd Image With Padded 5x5", 2, 11, 13, {19, 23}, {5, 5}, {1, 1}, {2, 2}};
    conv2d_tests.compare(shape, false);
    conv2d_tests.compare(shape, true);
}

TEST(Conv2dForwardRocmFloat32, MatchesMIOpen_GroupedStridedPointwiseTiles)
{
    const cases::Shape shape{"Large Strided Pointwise With Partial Tile Groups", 48, 1024, 129, {14, 14}, {1, 1}, {2, 2}};
    conv2d_tests.compare(shape, false);
    conv2d_tests.compare(shape, true);
}

TEST(Conv2dForwardRocmFloat32, OmitsPaddedTapsWithInfiniteWeights)
{
    const auto device = kl::Device::rocm();
    kl::Tensor host_input({1, 1, 33, 33});
    auto *input_values = static_cast<float *>(host_input.data());
    std::fill_n(input_values, host_input.numel(), 1.0F);

    kl::Tensor host_filters({8, 1, 3, 3});
    auto *filter_values = static_cast<float *>(host_filters.data());
    std::fill_n(filter_values, host_filters.numel(), 1.0F);
    filter_values[0] = std::numeric_limits<float>::infinity();

    const auto input = host_input.to(device);
    const auto filters = host_filters.to(device);
    kl::Tensor output({1, 8, 33, 33}, kl::DType::Float32, device);
    kl::conv2d(input, filters, nullptr, output, {.padding_h = 1, .padding_w = 1});

    kl::synchronize(device);
    const auto host_output = output.to(kl::Device::cpu());
    const auto *values = static_cast<const float *>(host_output.data());
    EXPECT_EQ(values[0], 4.0F);
    EXPECT_EQ(values[34], std::numeric_limits<float>::infinity());
}

TEST(Conv2dForwardRocmFloat32, RejectsInvalidGeometry)
{
    kl::test::conv2d_forward::rejectsInvalidGeometry(kl::Device::rocm());
}

TEST(Conv2dForwardRocmFloat32, RejectsInvalidTensorMetadata)
{
    kl::test::conv2d_forward::rejectsInvalidTensorMetadata(kl::Device::rocm());
}

TEST(Conv2dForwardRocmFloat32, BenchmarkAgainstMIOpen_NoBias)
{
    conv2d_tests.benchmark(cases::benchmark_shapes, false);
}

TEST(Conv2dForwardRocmFloat32, BenchmarkAgainstMIOpen_WithBias)
{
    conv2d_tests.benchmark(cases::benchmark_shapes, true);
}

TEST(Conv2dForwardRocmFloat32, BenchmarkVramStressAgainstMIOpen_NoBias)
{
    conv2d_tests.benchmark(cases::vram_stress_shapes, false);
}

TEST(Conv2dForwardRocmFloat32, BenchmarkVramStressAgainstMIOpen_WithBias)
{
    conv2d_tests.benchmark(cases::vram_stress_shapes, true);
}

#endif // KL_ENABLE_ROCM
