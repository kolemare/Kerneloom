#include "common/test_options.hpp"
#include "suites/cpu/vendor/onednn_test_support.hpp"

#include <kernels/cpu/pooling/avgpool2d_cpu_float32.hpp>

#include <cstddef>

namespace
{
    namespace options = kl::test::options::avgpool2d_forward_float32;

    void runCase(
        const char *benchmark_name,
        std::size_t batch_size,
        std::size_t channels,
        std::size_t input_height,
        std::size_t input_width,
        std::size_t output_height,
        std::size_t output_width,
        std::size_t kernel_height,
        std::size_t kernel_width,
        std::size_t stride_height,
        std::size_t stride_width,
        std::size_t padding_height,
        std::size_t padding_width)
    {
        const auto input = kl::test::makeCpuFloatTensor(
            {batch_size, channels, input_height, input_width}, -1.0, 1.0, 11);
        kl::Tensor actual({batch_size, channels, output_height, output_width});
        kl::Tensor expected(actual.shape());
        const kl::Pooling2dOptions pooling_options{
            kernel_height, kernel_width, stride_height, stride_width, padding_height, padding_width};
        const auto kernel = [&] { kl::avgpool2d_cpu_float32(input, actual, pooling_options); };
        const auto reference = kl::test::makeOneDnnPoolingForward(
            input, expected, pooling_options, kl::test::PoolingKind::Average);

        if (benchmark_name)
        {
            kl::test::benchmarkOneDnnComparison(benchmark_name, options::warmup_iterations,
                options::measured_iterations, kernel, reference);
        }
        else
        {
            kernel();
            reference();
        }

        EXPECT_TRUE(kl::test::tensorCompare(expected, actual, options::absolute_tolerance, options::relative_tolerance));
    }
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, MatchesOneDnn_RegularLarge)
{
    runCase(
        nullptr,
        options::regular_large::batch_size,
        options::regular_large::channels,
        options::regular_large::input_height,
        options::regular_large::input_width,
        options::regular_large::output_height,
        options::regular_large::output_width,
        options::regular_large::kernel_height,
        options::regular_large::kernel_width,
        options::regular_large::stride_height,
        options::regular_large::stride_width,
        options::regular_large::padding_height,
        options::regular_large::padding_width);
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, MatchesOneDnn_DemandingOddShape)
{
    runCase(
        nullptr,
        options::demanding_odd_shape::batch_size,
        options::demanding_odd_shape::channels,
        options::demanding_odd_shape::input_height,
        options::demanding_odd_shape::input_width,
        options::demanding_odd_shape::output_height,
        options::demanding_odd_shape::output_width,
        options::demanding_odd_shape::kernel_height,
        options::demanding_odd_shape::kernel_width,
        options::demanding_odd_shape::stride_height,
        options::demanding_odd_shape::stride_width,
        options::demanding_odd_shape::padding_height,
        options::demanding_odd_shape::padding_width);
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, MatchesOneDnn_PaddedStrideOne)
{
    runCase(
        nullptr,
        options::padded_stride_one::batch_size,
        options::padded_stride_one::channels,
        options::padded_stride_one::input_height,
        options::padded_stride_one::input_width,
        options::padded_stride_one::output_height,
        options::padded_stride_one::output_width,
        options::padded_stride_one::kernel_height,
        options::padded_stride_one::kernel_width,
        options::padded_stride_one::stride_height,
        options::padded_stride_one::stride_width,
        options::padded_stride_one::padding_height,
        options::padded_stride_one::padding_width);
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, MatchesOneDnn_PaddedStrideTwo)
{
    runCase(
        nullptr,
        options::padded_stride_two::batch_size,
        options::padded_stride_two::channels,
        options::padded_stride_two::input_height,
        options::padded_stride_two::input_width,
        options::padded_stride_two::output_height,
        options::padded_stride_two::output_width,
        options::padded_stride_two::kernel_height,
        options::padded_stride_two::kernel_width,
        options::padded_stride_two::stride_height,
        options::padded_stride_two::stride_width,
        options::padded_stride_two::padding_height,
        options::padded_stride_two::padding_width);
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, BenchmarkAgainstOneDnn_RegularLarge)
{
    runCase(
        "AvgPool2d Forward CPU Float32 Regular Large",
        options::regular_large::batch_size,
        options::regular_large::channels,
        options::regular_large::input_height,
        options::regular_large::input_width,
        options::regular_large::output_height,
        options::regular_large::output_width,
        options::regular_large::kernel_height,
        options::regular_large::kernel_width,
        options::regular_large::stride_height,
        options::regular_large::stride_width,
        options::regular_large::padding_height,
        options::regular_large::padding_width);
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, BenchmarkAgainstOneDnn_DemandingOddShape)
{
    runCase(
        "AvgPool2d Forward CPU Float32 Demanding Odd Shape",
        options::demanding_odd_shape::batch_size,
        options::demanding_odd_shape::channels,
        options::demanding_odd_shape::input_height,
        options::demanding_odd_shape::input_width,
        options::demanding_odd_shape::output_height,
        options::demanding_odd_shape::output_width,
        options::demanding_odd_shape::kernel_height,
        options::demanding_odd_shape::kernel_width,
        options::demanding_odd_shape::stride_height,
        options::demanding_odd_shape::stride_width,
        options::demanding_odd_shape::padding_height,
        options::demanding_odd_shape::padding_width);
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, BenchmarkAgainstOneDnn_PaddedStrideOne)
{
    runCase(
        "AvgPool2d Forward CPU Float32 Padded Stride One",
        options::padded_stride_one::batch_size,
        options::padded_stride_one::channels,
        options::padded_stride_one::input_height,
        options::padded_stride_one::input_width,
        options::padded_stride_one::output_height,
        options::padded_stride_one::output_width,
        options::padded_stride_one::kernel_height,
        options::padded_stride_one::kernel_width,
        options::padded_stride_one::stride_height,
        options::padded_stride_one::stride_width,
        options::padded_stride_one::padding_height,
        options::padded_stride_one::padding_width);
}

TEST(AvgPool2dForwardCpuOneDnnFloat32, BenchmarkAgainstOneDnn_PaddedStrideTwo)
{
    runCase(
        "AvgPool2d Forward CPU Float32 Padded Stride Two",
        options::padded_stride_two::batch_size,
        options::padded_stride_two::channels,
        options::padded_stride_two::input_height,
        options::padded_stride_two::input_width,
        options::padded_stride_two::output_height,
        options::padded_stride_two::output_width,
        options::padded_stride_two::kernel_height,
        options::padded_stride_two::kernel_width,
        options::padded_stride_two::stride_height,
        options::padded_stride_two::stride_width,
        options::padded_stride_two::padding_height,
        options::padded_stride_two::padding_width);
}
