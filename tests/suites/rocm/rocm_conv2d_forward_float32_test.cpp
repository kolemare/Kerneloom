#include <gtest/gtest.h>

#ifdef KL_ENABLE_ROCM

#include "common/conv2d_forward_tests.hpp"
#include "suites/rocm/vendor/miopen_conv2d.hiph"

#include <kernels/rocm/conv2d/conv2d_rocm_float32_general.hiph>

namespace
{
    namespace cases = kl::test::options::conv2d_forward;

    const kl::test::conv2d_forward::Tests<kl::test::MiopenConv2dForwardFloat32, kl::conv2d_rocm_float32_general>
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
