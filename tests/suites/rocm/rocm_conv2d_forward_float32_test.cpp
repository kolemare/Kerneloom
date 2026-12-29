#include <gtest/gtest.h>

#ifdef KL_ENABLE_ROCM

#include "common/conv2d_forward_tests.hpp"
#include "suites/rocm/vendor/miopen_conv2d.hiph"

#include <kernels/rocm/conv2d/conv2d_rocm_float32_tiled.hiph>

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

TEST(Conv2dForwardRocmFloat32, MatchesMIOpen_WinogradWithSpatialAndChannelTails)
{
    const cases::Shape shape{"Winograd 3x3 With Spatial And Channel Tails", 2, 65, 67,
                             {25, 29}, {3, 3}, {1, 1}, {1, 0}};
    conv2d_tests.compare(shape, false);
    conv2d_tests.compare(shape, true);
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

TEST(Conv2dForwardRocmFloat32, PointwiseOmitsPaddedTapsWithNonFiniteWeights)
{
    kl::test::conv2d_forward::pointwiseOmitsPaddedTapsWithNonFiniteWeights(kl::Device::rocm());
}

TEST(Conv2dForwardRocmFloat32, HandlesWidePaddingAndStride)
{
    kl::test::conv2d_forward::handlesWidePaddingAndStride(kl::Device::rocm());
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
    kl::test::conv2d_forward::omitsPaddedTapsWithInfiniteWeights(kl::Device::rocm());
}

TEST(Conv2dForwardRocmFloat32, WinogradOmitsPaddedTapsWithInfiniteWeights)
{
    kl::test::conv2d_forward::omitsPaddedTapsWithInfiniteWeights(kl::Device::rocm(), 32, 64, 9);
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
