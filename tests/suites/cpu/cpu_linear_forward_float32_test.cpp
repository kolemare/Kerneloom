#include "options/linear_forward_options.hpp"
#include "suites/cpu/vendor/onednn_test_support.hpp"

#include <kernels/cpu/linear/linear_cpu_float32.hpp>

#include <optional>
#include <string>

namespace
{
    namespace options = kl::test::options::linear_forward;

    void runCase(const options::Shape &shape, bool with_bias, bool benchmark)
    {
        SCOPED_TRACE(shape.name);
        const auto input = kl::test::makeCpuFloatTensor({shape.batch_size, shape.input_features}, -1.0, 1.0, 11);
        const auto weights = kl::test::makeCpuFloatTensor({shape.output_features, shape.input_features}, -1.0, 1.0, 22);
        std::optional<kl::Tensor> bias;
        if (with_bias)
        {
            bias.emplace(kl::test::makeCpuFloatTensor({shape.output_features}, -1.0, 1.0, 33));
        }
        const kl::Tensor *bias_input = bias ? &*bias : nullptr;

        kl::Tensor actual({shape.batch_size, shape.output_features});
        kl::Tensor expected(actual.shape());
        const auto kernel = [&] { kl::linear_cpu_float32(input, weights, bias_input, actual); };
        const auto reference = kl::test::makeOneDnnLinearForward(input, weights, bias_input, expected);

        if (benchmark)
        {
            const std::string name = std::string(with_bias ? "Linear Forward With Bias " : "Linear Forward No Bias ") + shape.name;
            kl::test::benchmarkOneDnnComparison(name.c_str(), options::warmup_iterations,
                options::measured_iterations, kernel, reference);
            return;
        }

        kernel();
        reference();
        EXPECT_TRUE(kl::test::tensorCompare(expected, actual,
            options::float32_absolute_tolerance, options::float32_relative_tolerance,
            kl::test::options::tensor_compare::max_mismatch_ratio));
    }
}

TEST(LinearForwardCpuFloat32, MatchesOneDnn_NoBias)
{
    for (const auto &shape : options::validation_shapes)
    {
        runCase(shape, false, false);
    }
}

TEST(LinearForwardCpuFloat32, MatchesOneDnn_WithBias)
{
    for (const auto &shape : options::validation_shapes)
    {
        runCase(shape, true, false);
    }
}

TEST(LinearForwardCpuFloat32, BenchmarkAgainstOneDnn_NoBias)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.supportsBias(false))
        {
            runCase(benchmark.forCpuBenchmark(), false, true);
        }
    }
}

TEST(LinearForwardCpuFloat32, BenchmarkAgainstOneDnn_WithBias)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.supportsBias(true))
        {
            runCase(benchmark.forCpuBenchmark(), true, true);
        }
    }
}
