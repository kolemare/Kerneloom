#include "options/activation_forward_options.hpp"
#include "suites/cpu/vendor/onednn_test_support.hpp"

#include <kernels/cpu/activation/relu_cpu_float32.hpp>
#include <kernels/cpu/activation/sigmoid_cpu_float32.hpp>
#include <kernels/cpu/activation/softmax_cpu_float32.hpp>
#include <kernels/cpu/activation/tanh_cpu_float32.hpp>

#include <string>

namespace
{
    namespace options = kl::test::options::activation_forward;
    using ActivationKernel = void (*)(kl::Tensor &);

    void runCase(
        const kl::Shape &shape,
        double lower,
        double upper,
        unsigned int seed,
        kl::ActivationType type,
        ActivationKernel activation,
        double absolute_tolerance,
        double relative_tolerance,
        const char *benchmark_name = nullptr)
    {
        auto actual = kl::test::makeCpuFloatTensor(shape, lower, upper, seed);
        auto expected = kl::test::makeCpuFloatTensor(shape, lower, upper, seed);
        const auto kernel = [&] { activation(actual); };
        const auto reference = kl::test::makeOneDnnActivationForward(type, expected);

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
        EXPECT_TRUE(kl::test::tensorCompare(expected, actual, absolute_tolerance, relative_tolerance));
    }

    void runElementwiseCorrectness(
        const options::ElementwiseShape &shape, double lower, double upper, unsigned int seed,
        kl::ActivationType type, ActivationKernel kernel, double absolute_tolerance, double relative_tolerance)
    {
        SCOPED_TRACE(shape.name);
        runCase({1, 1, 1, shape.element_count}, lower, upper, seed, type, kernel,
            absolute_tolerance, relative_tolerance);
    }

    void runSoftmaxCorrectness(const options::SoftmaxShape &shape)
    {
        SCOPED_TRACE(shape.name);
        runCase({shape.batch_size, shape.class_count, 1, 1}, -10.0, 10.0, 44,
            kl::ActivationType::Softmax, kl::softmax_cpu_float32,
            options::softmax_float32_absolute_tolerance, options::softmax_float32_relative_tolerance);
    }

    void runElementwiseBenchmark(
        const char *benchmark_name, const options::ElementwiseShape &shape,
        double lower, double upper, unsigned int seed, kl::ActivationType type, ActivationKernel kernel)
    {
        SCOPED_TRACE(shape.name);
        const std::string label = std::string(benchmark_name) + " " + shape.name;
        runCase({1, 1, 1, shape.element_count}, lower, upper, seed, type, kernel,
            options::elementwise_float32_absolute_tolerance, options::elementwise_float32_relative_tolerance,
            label.c_str());
    }

    void runSoftmaxBenchmark(const char *benchmark_name, const options::SoftmaxShape &shape)
    {
        SCOPED_TRACE(shape.name);
        const std::string label = std::string(benchmark_name) + " " + shape.name;
        runCase({shape.batch_size, shape.class_count, 1, 1}, -10.0, 10.0, 44,
            kl::ActivationType::Softmax, kl::softmax_cpu_float32,
            options::softmax_float32_absolute_tolerance, options::softmax_float32_relative_tolerance,
            label.c_str());
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, ReluCorrectness)
{
    for (const auto &shape : options::elementwise_correctness_shapes)
    {
        runElementwiseCorrectness(
            shape,
            -10.0,
            10.0,
            11,
            kl::ActivationType::ReLU,
            kl::relu_cpu_float32,
            options::elementwise_float32_absolute_tolerance,
            options::elementwise_float32_relative_tolerance);
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, SigmoidCorrectness)
{
    for (const auto &shape : options::elementwise_correctness_shapes)
    {
        runElementwiseCorrectness(
            shape,
            -8.0,
            8.0,
            22,
            kl::ActivationType::Sigmoid,
            kl::sigmoid_cpu_float32,
            options::elementwise_float32_absolute_tolerance,
            options::elementwise_float32_relative_tolerance);
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, TanhCorrectness)
{
    for (const auto &shape : options::elementwise_correctness_shapes)
    {
        runElementwiseCorrectness(
            shape,
            -8.0,
            8.0,
            33,
            kl::ActivationType::Tanh,
            kl::tanh_cpu_float32,
            options::elementwise_float32_absolute_tolerance,
            options::elementwise_float32_relative_tolerance);
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, SoftmaxCorrectness)
{
    for (const auto &shape : options::softmax_correctness_shapes)
    {
        runSoftmaxCorrectness(
            shape);
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, ReluBenchmark)
{
    for (const auto &shape : options::elementwise_benchmark_shapes)
    {
        runElementwiseBenchmark(
            "ReLU Forward CPU Float32",
            shape,
            -10.0,
            10.0,
            11,
            kl::ActivationType::ReLU,
            kl::relu_cpu_float32);
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, SigmoidBenchmark)
{
    for (const auto &shape : options::elementwise_benchmark_shapes)
    {
        runElementwiseBenchmark(
            "Sigmoid Forward CPU Float32",
            shape,
            -8.0,
            8.0,
            22,
            kl::ActivationType::Sigmoid,
            kl::sigmoid_cpu_float32);
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, TanhBenchmark)
{
    for (const auto &shape : options::elementwise_benchmark_shapes)
    {
        runElementwiseBenchmark(
            "Tanh Forward CPU Float32",
            shape,
            -8.0,
            8.0,
            33,
            kl::ActivationType::Tanh,
            kl::tanh_cpu_float32);
    }
}

TEST(ActivationForwardCpuOneDnnFloat32, SoftmaxBenchmark)
{
    for (const auto &shape : options::softmax_benchmark_shapes)
    {
        runSoftmaxBenchmark(
            "Softmax Forward CPU Float32",
            shape);
    }
}
