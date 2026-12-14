#include "common/test_options.hpp"
#include "suites/cpu/vendor/onednn_test_support.hpp"

#include <core/copy.hpp>
#include <kernels/cpu/activation/backward_relu_cpu_float32.hpp>
#include <kernels/cpu/activation/backward_sigmoid_cpu_float32.hpp>
#include <kernels/cpu/activation/backward_softmax_cpu_float32.hpp>
#include <kernels/cpu/activation/backward_tanh_cpu_float32.hpp>
#include <kernels/cpu/activation/relu_cpu_float32.hpp>
#include <kernels/cpu/activation/sigmoid_cpu_float32.hpp>
#include <kernels/cpu/activation/softmax_cpu_float32.hpp>
#include <kernels/cpu/activation/tanh_cpu_float32.hpp>

namespace
{
    namespace options = kl::test::options::activation_backward_float32;
    using ForwardKernel = void (*)(kl::Tensor &);
    using BackwardKernel = void (*)(const kl::Tensor &, kl::Tensor &);

    void runCase(
        const kl::Shape &shape,
        double lower,
        double upper,
        unsigned int input_seed,
        unsigned int gradient_seed,
        kl::ActivationType type,
        ForwardKernel forward_kernel,
        BackwardKernel backward_kernel,
        double absolute_tolerance,
        double relative_tolerance,
        const char *benchmark_name = nullptr)
    {
        auto actual_output = kl::test::makeCpuFloatTensor(shape, lower, upper, input_seed);
        auto expected_output = kl::test::makeCpuFloatTensor(shape, lower, upper, input_seed);
        forward_kernel(actual_output);
        kl::test::makeOneDnnActivationForward(type, expected_output)();

        auto actual_gradient = kl::test::makeCpuFloatTensor(shape, -1.0, 1.0, gradient_seed);
        const auto upstream_gradient = kl::test::makeCpuFloatTensor(shape, -1.0, 1.0, gradient_seed);
        kl::Tensor expected_gradient(shape);
        const auto kernel = [&] { backward_kernel(actual_output, actual_gradient); };
        const auto reference = kl::test::makeOneDnnActivationBackward(
            type, expected_output, upstream_gradient, expected_gradient);

        if (benchmark_name)
        {
            kl::test::benchmarkOneDnnComparison(benchmark_name, options::warmup_iterations,
                options::measured_iterations, kernel, reference);
            kl::copy(actual_gradient, upstream_gradient);
        }

        kernel();
        reference();
        EXPECT_TRUE(kl::test::tensorCompare(expected_gradient, actual_gradient, absolute_tolerance, relative_tolerance));
    }

    void runElementwiseCorrectness(
        std::size_t element_count, double lower, double upper, unsigned int input_seed, unsigned int gradient_seed,
        kl::ActivationType type, ForwardKernel forward_kernel, BackwardKernel backward_kernel,
        double absolute_tolerance, double relative_tolerance)
    {
        runCase({1, 1, 1, element_count}, lower, upper, input_seed, gradient_seed, type,
            forward_kernel, backward_kernel, absolute_tolerance, relative_tolerance);
    }

    void runSoftmaxCorrectness(std::size_t batch_size, std::size_t class_count)
    {
        runCase({batch_size, class_count, 1, 1}, -10.0, 10.0, 44, 55,
            kl::ActivationType::Softmax, kl::softmax_cpu_float32, kl::backward_softmax_cpu_float32,
            options::softmax_absolute_tolerance, options::softmax_relative_tolerance);
    }

    void runElementwiseBenchmark(
        const char *benchmark_name, std::size_t element_count, double lower, double upper,
        unsigned int input_seed, unsigned int gradient_seed, kl::ActivationType type,
        ForwardKernel forward_kernel, BackwardKernel backward_kernel)
    {
        runCase({1, 1, 1, element_count}, lower, upper, input_seed, gradient_seed, type,
            forward_kernel, backward_kernel,
            options::elementwise_absolute_tolerance, options::elementwise_relative_tolerance, benchmark_name);
    }

    void runSoftmaxBenchmark(const char *benchmark_name, std::size_t batch_size, std::size_t class_count)
    {
        runCase({batch_size, class_count, 1, 1}, -10.0, 10.0, 44, 55,
            kl::ActivationType::Softmax, kl::softmax_cpu_float32, kl::backward_softmax_cpu_float32,
            options::softmax_absolute_tolerance, options::softmax_relative_tolerance, benchmark_name);
    }
}

TEST(ActivationBackwardCpuOneDnnFloat32, ReluCorrectness_HugeTensor)
{
    runElementwiseCorrectness(
        options::elementwise_huge::element_count,
        -10.0,
        10.0,
        11,
        66,
        kl::ActivationType::ReLU,
        kl::relu_cpu_float32,
        kl::backward_relu_cpu_float32,
        options::elementwise_absolute_tolerance,
        options::elementwise_relative_tolerance);
}

TEST(ActivationBackwardCpuOneDnnFloat32, SigmoidCorrectness_HugeTensor)
{
    runElementwiseCorrectness(
        options::elementwise_huge::element_count,
        -8.0,
        8.0,
        22,
        77,
        kl::ActivationType::Sigmoid,
        kl::sigmoid_cpu_float32,
        kl::backward_sigmoid_cpu_float32,
        options::elementwise_absolute_tolerance,
        options::elementwise_relative_tolerance);
}

TEST(ActivationBackwardCpuOneDnnFloat32, TanhCorrectness_HugeTensor)
{
    runElementwiseCorrectness(
        options::elementwise_huge::element_count,
        -8.0,
        8.0,
        33,
        88,
        kl::ActivationType::Tanh,
        kl::tanh_cpu_float32,
        kl::backward_tanh_cpu_float32,
        options::elementwise_absolute_tolerance,
        options::elementwise_relative_tolerance);
}

TEST(ActivationBackwardCpuOneDnnFloat32, SoftmaxCorrectness_HugeTensor)
{
    runSoftmaxCorrectness(
        options::softmax_huge::batch_size,
        options::softmax_huge::class_count);
}

TEST(ActivationBackwardCpuOneDnnFloat32, ReluBenchmark_HugeTensor)
{
    runElementwiseBenchmark(
        "ReLU Backward CPU Float32 Huge Tensor",
        options::elementwise_odd_huge::element_count,
        -10.0,
        10.0,
        11,
        66,
        kl::ActivationType::ReLU,
        kl::relu_cpu_float32,
        kl::backward_relu_cpu_float32);
}

TEST(ActivationBackwardCpuOneDnnFloat32, SigmoidBenchmark_HugeTensor)
{
    runElementwiseBenchmark(
        "Sigmoid Backward CPU Float32 Huge Tensor",
        options::elementwise_odd_huge::element_count,
        -8.0,
        8.0,
        22,
        77,
        kl::ActivationType::Sigmoid,
        kl::sigmoid_cpu_float32,
        kl::backward_sigmoid_cpu_float32);
}

TEST(ActivationBackwardCpuOneDnnFloat32, TanhBenchmark_HugeTensor)
{
    runElementwiseBenchmark(
        "Tanh Backward CPU Float32 Huge Tensor",
        options::elementwise_odd_huge::element_count,
        -8.0,
        8.0,
        33,
        88,
        kl::ActivationType::Tanh,
        kl::tanh_cpu_float32,
        kl::backward_tanh_cpu_float32);
}

TEST(ActivationBackwardCpuOneDnnFloat32, SoftmaxBenchmark_HugeTensor)
{
    runSoftmaxBenchmark(
        "Softmax Backward CPU Float32 Huge Tensor",
        options::softmax_odd_huge::batch_size,
        options::softmax_odd_huge::class_count);
}
