#ifndef KL_TEST_CONV2D_FORWARD_TESTS_HPP
#define KL_TEST_CONV2D_FORWARD_TESTS_HPP

#include "common/benchmark_report.hpp"
#include "common/benchmark_timer.hpp"
#include "common/tensor_compare.hpp"
#include "common/tensor_factory.hpp"
#include "common/test_options.hpp"
#include "options/conv2d_forward_options.hpp"

#include <gtest/gtest.h>
#include <core/synchronize.hpp>
#include <ops/conv2d.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace kl::test::conv2d_forward
{
    namespace cases = options::conv2d_forward;

    template <typename Reference, auto Kernel>
    class Tests
    {
    public:
        Tests(Device device, const char *backend, const char *vendor, const char *biased_vendor)
            : device_(device), backend_(backend), vendor_(vendor), biased_vendor_(biased_vendor)
        {
        }

        void compare(bool with_bias) const
        {
            for (const auto &shape : cases::validation_shapes)
            {
                compare(shape, with_bias);
            }
        }

        void compare(const cases::Shape &shape, bool with_bias) const
        {
            SCOPED_TRACE(shape.name);
            ASSERT_NO_THROW(runCase(shape, with_bias, false));
        }

        void benchmark(std::span<const cases::BenchmarkCase> benchmarks, bool with_bias) const
        {
            for (const auto &benchmark : benchmarks)
            {
                if (benchmark.supportsBias(with_bias))
                {
                    SCOPED_TRACE(benchmark.shape.name);
                    ASSERT_NO_THROW(runCase(benchmark.shape, with_bias, true));
                }
            }
        }

    private:
        void runCase(const cases::Shape &shape, bool with_bias, bool benchmark) const
        {
            const auto device = device_;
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
            Reference reference(input, filters, bias_input, expected, conv_options, cases::vendor_workspace_limit);

            if (benchmark)
            {
                constexpr bool print_each_iteration = kl::test::options::benchmark::print_each_iteration;
                const std::string kerneloom_name = std::string("Kerneloom ") + backend_;
                const double kerneloom_ms = kl::test::benchmarkGpu(
                    device, cases::warmup_iterations, cases::measured_iterations,
                    print_each_iteration, kerneloom_name.c_str(),
                    [&] { Kernel(input, filters, bias_input, actual, conv_options); });
                const char *vendor_name = with_bias ? biased_vendor_ : vendor_;
                const double vendor_ms = kl::test::benchmarkGpu(
                    device, cases::warmup_iterations, cases::measured_iterations,
                    print_each_iteration, vendor_name, [&] { reference.run(); });
                const std::string name =
                    std::string("Conv2d Forward ") + backend_ +
                    (with_bias ? " Float32 With Bias " : " Float32 No Bias ") + shape.name;
                kl::test::printBenchmarkComparison(name.c_str(), kerneloom_name.c_str(), kerneloom_ms, vendor_name, vendor_ms);
                return;
            }

            kl::conv2d(input, filters, bias_input, actual, conv_options);
            reference.run();
            EXPECT_TRUE(kl::test::tensorCompare(
                expected, actual, cases::float32_absolute_tolerance, cases::float32_relative_tolerance,
                kl::test::options::tensor_compare::max_mismatch_ratio));
        }

        Device device_;
        const char *backend_;
        const char *vendor_;
        const char *biased_vendor_;
    };

    inline kl::Tensor makeHostTensor(const kl::Shape &shape, std::initializer_list<float> values)
    {
        kl::Tensor tensor(shape);
        if (values.size() != tensor.numel())
        {
            throw std::invalid_argument("Conv2d fixture values do not match the tensor shape");
        }
        std::copy(values.begin(), values.end(), static_cast<float *>(tensor.data()));
        return tensor;
    }

    inline void handlesWidePaddingAndStride(Device device)
    {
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

    inline void omitsPaddedTapsWithInfiniteWeights(
        Device device, std::size_t input_channels = 1, std::size_t output_channels = 8, std::size_t batch = 1)
    {
        constexpr std::size_t size = 33;
        kl::Tensor host_input({batch, input_channels, size, size});
        auto *input_values = static_cast<float *>(host_input.data());
        std::fill_n(input_values, host_input.numel(), 1.0F);

        kl::Tensor host_filters({output_channels, input_channels, 3, 3});
        auto *filter_values = static_cast<float *>(host_filters.data());
        std::fill_n(filter_values, host_filters.numel(), 1.0F);
        filter_values[0] = std::numeric_limits<float>::infinity();

        const auto input = host_input.to(device);
        const auto filters = host_filters.to(device);
        kl::Tensor output({batch, output_channels, size, size}, kl::DType::Float32, device);
        kl::conv2d(input, filters, nullptr, output, {.padding_h = 1, .padding_w = 1});

        kl::synchronize(device);
        const auto host_output = output.to(kl::Device::cpu());
        const auto *values = static_cast<const float *>(host_output.data());
        for (std::size_t image = 0; image < batch; ++image)
        {
            const auto *channel = values + image * output_channels * size * size;
            EXPECT_EQ(channel[0], 4.0F * static_cast<float>(input_channels));
            EXPECT_EQ(channel[size + 1], std::numeric_limits<float>::infinity());
            EXPECT_EQ(channel[size * size - 1], std::numeric_limits<float>::infinity());
        }
    }

    inline void pointwiseOmitsPaddedTapsWithNonFiniteWeights(Device device)
    {
        constexpr std::size_t input_size = 23;
        constexpr std::size_t output_size = 13;
        constexpr std::size_t output_channels = 17;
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

    inline void crossCorrelatesAndBroadcastsBias(Device device)
    {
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

    inline void rejectsInvalidGeometry(Device device)
    {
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

    inline void rejectsInvalidTensorMetadata(Device device)
    {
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
}

#endif // KL_TEST_CONV2D_FORWARD_TESTS_HPP
