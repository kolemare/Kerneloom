#include <gtest/gtest.h>

#ifdef KL_ENABLE_CUDA

#include "common/conv2d_forward_tests.hpp"
#include "suites/cuda/vendor/cudnn_conv2d.cuh"

#include <kernels/cuda/conv2d/conv2d_cuda_float32_general.cuh>

namespace
{
    namespace cases = kl::test::options::conv2d_forward;

    const kl::test::conv2d_forward::Tests<kl::test::CudnnConv2dForwardFloat32, kl::conv2d_cuda_float32_general>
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

TEST(Conv2dForwardCudaFloat32, CrossCorrelatesAndBroadcastsBias)
{
    kl::test::conv2d_forward::crossCorrelatesAndBroadcastsBias(kl::Device::cuda());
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
