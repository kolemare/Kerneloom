#include <gtest/gtest.h>

#ifdef KL_ENABLE_CUDA

#include "common/benchmark_report.hpp"
#include "common/benchmark_timer.hpp"
#include "common/tensor_compare.hpp"
#include "common/tensor_factory.hpp"
#include "common/test_options.hpp"
#include "options/conv2d_forward_options.hpp"
#include "suites/cuda/vendor/cudnn_conv2d.cuh"

#include <kernels/cuda/conv2d/conv2d_cuda_float32_general.cuh>
#include <ops/conv2d.hpp>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace
{
    namespace options = kl::test::options::conv2d_forward;

    void runCase(const options::Shape &shape, bool with_bias, bool benchmark)
    {
        SCOPED_TRACE(shape.name);
        const auto device = kl::Device::cuda();
        constexpr auto dtype = kl::DType::Float32;
        const auto input = kl::test::makeRandomTensor(
            {shape.batch_size, shape.input_channels, shape.input.height, shape.input.width},
            dtype, device, -1.0, 1.0, 11);
        const auto filters = kl::test::makeRandomTensor(
            {shape.output_channels, shape.input_channels, shape.filter.height, shape.filter.width},
            dtype, device, -1.0, 1.0, 22);
        std::optional<kl::Tensor> bias;
        if (with_bias)
        {
            bias.emplace(kl::test::makeRandomTensor({shape.output_channels}, dtype, device, -1.0, 1.0, 33));
        }
        const kl::Tensor *bias_input = bias ? &*bias : nullptr;
        const kl::Conv2dOptions conv_options{
            .stride_h = shape.stride.height,
            .stride_w = shape.stride.width,
            .padding_h = shape.padding.height,
            .padding_w = shape.padding.width,
            .use_bias = with_bias,
        };
        const std::size_t output_height =
            (shape.input.height + 2 * shape.padding.height - shape.filter.height) / shape.stride.height + 1;
        const std::size_t output_width =
            (shape.input.width + 2 * shape.padding.width - shape.filter.width) / shape.stride.width + 1;
        const kl::Shape output_shape{shape.batch_size, shape.output_channels, output_height, output_width};
        kl::Tensor actual(output_shape, dtype, device);
        kl::Tensor expected(output_shape, dtype, device);
        kl::test::CudnnConv2dForwardFloat32 reference(input, filters, bias_input, expected, conv_options);

        if (benchmark)
        {
            constexpr bool print_each_iteration = kl::test::options::benchmark::print_each_iteration;
            const double kerneloom_ms = kl::test::benchmarkGpu(
                device, options::warmup_iterations, options::measured_iterations,
                print_each_iteration, "Kerneloom CUDA",
                [&] { kl::conv2d_cuda_float32_general(input, filters, bias_input, actual, conv_options); });
            const char *vendor_name = with_bias ? "cuDNN Conv + Bias Add" : "cuDNN";
            const double cudnn_ms = kl::test::benchmarkGpu(
                device, options::warmup_iterations, options::measured_iterations,
                print_each_iteration, vendor_name, [&] { reference.run(); });
            const std::string name =
                std::string(with_bias ? "Conv2d Forward CUDA Float32 With Bias " : "Conv2d Forward CUDA Float32 No Bias ") +
                shape.name;
            kl::test::printBenchmarkComparison(name.c_str(), "Kerneloom CUDA", kerneloom_ms, vendor_name, cudnn_ms);
            return;
        }

        kl::conv2d(input, filters, bias_input, actual, conv_options);
        reference.run();
        EXPECT_TRUE(kl::test::tensorCompare(
            expected, actual, options::float32_absolute_tolerance, options::float32_relative_tolerance,
            kl::test::options::tensor_compare::max_mismatch_ratio));
    }

    void runBenchmarks(std::span<const options::BenchmarkCase> benchmarks, bool with_bias)
    {
        for (const auto &benchmark : benchmarks)
        {
            if (benchmark.supportsBias(with_bias))
            {
                runCase(benchmark.shape, with_bias, true);
            }
        }
    }

    kl::Tensor makeHostTensor(const kl::Shape &shape, std::initializer_list<float> values)
    {
        kl::Tensor tensor(shape);
        if (values.size() != tensor.numel())
        {
            throw std::invalid_argument("Conv2d fixture values do not match the tensor shape");
        }
        std::copy(values.begin(), values.end(), static_cast<float *>(tensor.data()));
        return tensor;
    }
}

TEST(Conv2dForwardCudaFloat32, MatchesCuDNN_NoBias)
{
    for (const auto &shape : options::validation_shapes)
    {
        runCase(shape, false, false);
    }
}

TEST(Conv2dForwardCudaFloat32, MatchesCuDNN_WithBias)
{
    for (const auto &shape : options::validation_shapes)
    {
        runCase(shape, true, false);
    }
}

TEST(Conv2dForwardCudaFloat32, CrossCorrelatesAndBroadcastsBias)
{
    const auto device = kl::Device::cuda();
    const auto input = makeHostTensor({1, 1, 2, 3}, {1, 2, 3, 4, 5, 6}).to(device);
    const auto filters = makeHostTensor({2, 1, 2, 2}, {1, 2, 3, 4, 0, 1, -1, 0}).to(device);
    const auto bias = makeHostTensor({2}, {5, -3}).to(device);
    const kl::Shape output_shape{1, 2, 3, 1};
    kl::Tensor actual(output_shape, kl::DType::Float32, device);
    const auto expected = makeHostTensor(output_shape, {16, 42, 19, -4, -5, 2});
    const auto expected_without_bias = makeHostTensor(output_shape, {11, 37, 14, -1, -2, 5});
    kl::Conv2dOptions conv_options{.stride_w = 2, .padding_h = 1, .use_bias = true};

    kl::conv2d(input, filters, &bias, actual, conv_options);
    EXPECT_TRUE(kl::test::tensorCompare(expected, actual, 0.0, 0.0, 0.0));

    kl::conv2d(input, filters, nullptr, actual, conv_options);
    EXPECT_TRUE(kl::test::tensorCompare(expected_without_bias, actual, 0.0, 0.0, 0.0));

    conv_options.use_bias = false;
    kl::conv2d(input, filters, &bias, actual, conv_options);
    EXPECT_TRUE(kl::test::tensorCompare(expected_without_bias, actual, 0.0, 0.0, 0.0));
}

TEST(Conv2dForwardCudaFloat32, RejectsInvalidGeometry)
{
    const auto device = kl::Device::cuda();
    constexpr auto dtype = kl::DType::Float32;
    const kl::Tensor input({1, 2, 5, 7}, dtype, device);
    const kl::Tensor filters({3, 2, 3, 3}, dtype, device);
    kl::Tensor output({1, 3, 3, 5}, dtype, device);

    EXPECT_THROW(kl::conv2d(input, filters, nullptr, output, {.stride_h = 0}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, nullptr, output, {.stride_w = 0}), std::runtime_error);

    const kl::Tensor tall_filter({3, 2, 6, 3}, dtype, device);
    const kl::Tensor wide_filter({3, 2, 3, 8}, dtype, device);
    EXPECT_THROW(kl::conv2d(input, tall_filter, nullptr, output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, wide_filter, nullptr, output, {}), std::runtime_error);

    const kl::Tensor wrong_filter_channels({3, 1, 3, 3}, dtype, device);
    const kl::Tensor wrong_bias_channels({2}, dtype, device);
    EXPECT_THROW(kl::conv2d(input, wrong_filter_channels, nullptr, output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, &wrong_bias_channels, output, {.use_bias = true}), std::runtime_error);

    kl::Tensor wrong_batch({2, 3, 3, 5}, dtype, device);
    kl::Tensor wrong_channels({1, 2, 3, 5}, dtype, device);
    kl::Tensor wrong_height({1, 3, 4, 5}, dtype, device);
    kl::Tensor wrong_width({1, 3, 3, 6}, dtype, device);
    EXPECT_THROW(kl::conv2d(input, filters, nullptr, wrong_batch, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, nullptr, wrong_channels, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, nullptr, wrong_height, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, nullptr, wrong_width, {}), std::runtime_error);
}

TEST(Conv2dForwardCudaFloat32, RejectsInvalidTensorMetadata)
{
    const auto device = kl::Device::cuda();
    constexpr auto dtype = kl::DType::Float32;
    const kl::Tensor input({1, 2, 5, 7}, dtype, device);
    const kl::Tensor filters({3, 2, 3, 3}, dtype, device);
    kl::Tensor output({1, 3, 3, 5}, dtype, device);
    const kl::Conv2dOptions with_bias{.use_bias = true};

    const kl::Tensor rank_three_input({2, 5, 7}, dtype, device);
    const kl::Tensor rank_three_filters({2, 3, 3}, dtype, device);
    kl::Tensor rank_three_output({3, 3, 5}, dtype, device);
    const kl::Tensor rank_two_bias({1, 3}, dtype, device);
    EXPECT_THROW(kl::conv2d(rank_three_input, filters, nullptr, output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, rank_three_filters, nullptr, output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, nullptr, rank_three_output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, &rank_two_bias, output, with_bias), std::runtime_error);

    const kl::Tensor double_input(input.shape(), kl::DType::Float64, device);
    const kl::Tensor double_filters(filters.shape(), kl::DType::Float64, device);
    kl::Tensor double_output(output.shape(), kl::DType::Float64, device);
    const kl::Tensor double_bias({3}, kl::DType::Float64, device);
    EXPECT_THROW(kl::conv2d(input, double_filters, nullptr, output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(double_input, double_filters, nullptr, double_output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, &double_bias, output, with_bias), std::runtime_error);

    const kl::Tensor column_major_input(input.shape(), dtype, device, kl::Layout::NCHW, kl::Storage::ColumnMajor);
    const kl::Tensor column_major_bias({3}, dtype, device, kl::Layout::Unknown, kl::Storage::ColumnMajor);
    EXPECT_THROW(kl::conv2d(column_major_input, filters, nullptr, output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, &column_major_bias, output, with_bias), std::runtime_error);

    const kl::Tensor host_filters(filters.shape(), dtype, kl::Device::cpu());
    const kl::Tensor host_bias({3}, dtype, kl::Device::cpu());
    EXPECT_THROW(kl::conv2d(input, host_filters, nullptr, output, {}), std::runtime_error);
    EXPECT_THROW(kl::conv2d(input, filters, &host_bias, output, with_bias), std::runtime_error);
}

TEST(Conv2dForwardCudaFloat32, BenchmarkAgainstCuDNN_NoBias)
{
    runBenchmarks(options::benchmark_shapes, false);
}

TEST(Conv2dForwardCudaFloat32, BenchmarkAgainstCuDNN_WithBias)
{
    runBenchmarks(options::benchmark_shapes, true);
}

TEST(Conv2dForwardCudaFloat32, BenchmarkVramStressAgainstCuDNN_NoBias)
{
    runBenchmarks(options::vram_stress_shapes, false);
}

TEST(Conv2dForwardCudaFloat32, BenchmarkVramStressAgainstCuDNN_WithBias)
{
    runBenchmarks(options::vram_stress_shapes, true);
}

#endif // KL_ENABLE_CUDA
