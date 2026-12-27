#include "options/linear_backward_options.hpp"
#include "suites/cpu/vendor/onednn_test_support.hpp"

#include <kernels/cpu/linear/backward_linear_cpu_float32.hpp>

#include <string>

namespace
{
    namespace options = kl::test::options::linear_backward;

    template <typename Kernel, typename Reference>
    void compareGradient(
        const char *gradient, const char *shape_name, const kl::Tensor &expected, const kl::Tensor &actual,
        const Kernel &kernel, const Reference &reference, bool benchmark)
    {
        if (benchmark)
        {
            const std::string name = std::string("Linear Backward ") + gradient + " " + shape_name;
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

    void runGradInput(const options::Shape &shape, bool benchmark)
    {
        SCOPED_TRACE(shape.name);
        const auto weights = kl::test::makeCpuFloatTensor({shape.output_features, shape.input_features}, -1.0, 1.0, 22);
        const auto grad_output = kl::test::makeCpuFloatTensor({shape.batch_size, shape.output_features}, -1.0, 1.0, 33);
        kl::Tensor actual({shape.batch_size, shape.input_features});
        kl::Tensor expected(actual.shape());
        const auto kernel = [&] { kl::backward_linear_grad_input_cpu_float32(weights, grad_output, actual); };
        const auto reference = kl::test::makeOneDnnLinearGradInput(weights, grad_output, expected);
        compareGradient("Grad Input", shape.name, expected, actual, kernel, reference, benchmark);
    }

    void runGradWeights(const options::Shape &shape, bool benchmark)
    {
        SCOPED_TRACE(shape.name);
        const auto input = kl::test::makeCpuFloatTensor({shape.batch_size, shape.input_features}, -1.0, 1.0, 11);
        const auto grad_output = kl::test::makeCpuFloatTensor({shape.batch_size, shape.output_features}, -1.0, 1.0, 33);
        kl::Tensor actual({shape.output_features, shape.input_features});
        kl::Tensor expected(actual.shape());
        const auto kernel = [&] { kl::backward_linear_grad_weights_cpu_float32(input, grad_output, actual); };
        const auto reference = kl::test::makeOneDnnLinearGradWeights(input, grad_output, expected);
        compareGradient("Grad Weights", shape.name, expected, actual, kernel, reference, benchmark);
    }

    void runGradBias(const options::Shape &shape, bool benchmark)
    {
        SCOPED_TRACE(shape.name);
        const auto grad_output = kl::test::makeCpuFloatTensor({shape.batch_size, shape.output_features}, -1.0, 1.0, 33);
        kl::Tensor actual({shape.output_features});
        kl::Tensor expected(actual.shape());
        const auto kernel = [&] { kl::backward_linear_grad_bias_cpu_float32(grad_output, actual); };
        const auto reference = kl::test::makeOneDnnLinearGradBias(grad_output, expected);
        compareGradient("Grad Bias", shape.name, expected, actual, kernel, reference, benchmark);
    }
}

TEST(LinearBackwardCpuFloat32, GradInputMatchesOneDnn)
{
    for (const auto &shape : options::validation_shapes)
    {
        runGradInput(shape, false);
    }
}

TEST(LinearBackwardCpuFloat32, GradWeightsMatchesOneDnn)
{
    for (const auto &shape : options::validation_shapes)
    {
        runGradWeights(shape, false);
    }
}

TEST(LinearBackwardCpuFloat32, GradBiasMatchesOneDnn)
{
    for (const auto &shape : options::validation_shapes)
    {
        runGradBias(shape, false);
    }
}

TEST(LinearBackwardCpuFloat32, GradInputBenchmarkAgainstOneDnn)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.includesInputAndWeights())
        {
            runGradInput(benchmark.forCpuBenchmark(), true);
        }
    }
}

TEST(LinearBackwardCpuFloat32, GradWeightsBenchmarkAgainstOneDnn)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.includesInputAndWeights())
        {
            runGradWeights(benchmark.forCpuBenchmark(), true);
        }
    }
}

TEST(LinearBackwardCpuFloat32, GradBiasBenchmarkAgainstOneDnn)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.includesBias())
        {
            runGradBias(benchmark.forCpuBenchmark(), true);
        }
    }
}
