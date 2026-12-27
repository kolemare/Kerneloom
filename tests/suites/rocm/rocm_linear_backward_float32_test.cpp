#include <gtest/gtest.h>

#ifdef KL_ENABLE_ROCM

#include "common/benchmark_report.hpp"
#include "common/benchmark_timer.hpp"
#include "common/tensor_compare.hpp"
#include "common/tensor_factory.hpp"
#include "common/test_options.hpp"

#include "options/linear_backward_options.hpp"

#include "suites/rocm/vendor/hipblaslt_linear.hiph"

#include <core/device.hpp>
#include <core/dtype.hpp>
#include <core/shape.hpp>
#include <core/tensor.hpp>

#include <kernels/rocm/linear/backward_linear_rocm_float32.hiph>
#include <ops/backward_linear.hpp>

#include <string>

namespace
{

    namespace options =
        kl::test::options::linear_backward;

    void runGradInputCorrectness(
        const options::Shape &shape)
    {
        SCOPED_TRACE(
            std::string("Shape: ") +
            shape.name);

        const auto weights =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.output_features,
                    shape.input_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                22);

        const auto grad_output =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.batch_size,
                    shape.output_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                33);

        kl::Tensor actual_grad_input(
            kl::Shape{
                shape.batch_size,
                shape.input_features},
            kl::DType::Float32,
            kl::Device::rocm());

        kl::backward_linear_grad_input_rocm_float32(
            weights,
            grad_output,
            actual_grad_input);

        kl::Tensor expected_grad_input(
            actual_grad_input.shape(), actual_grad_input.dtype(), actual_grad_input.device());
        auto reference = kl::test::prepareHipblasLtLinearGradInputFloat32(weights, grad_output, expected_grad_input);
        reference.run();

        EXPECT_TRUE(kl::test::tensorCompare(
            expected_grad_input,
            actual_grad_input,
            options::float32_absolute_tolerance,
            options::float32_relative_tolerance,
            kl::test::options::tensor_compare::max_mismatch_ratio));
    }

    void runGradWeightsCorrectness(
        const options::Shape &shape)
    {
        SCOPED_TRACE(
            std::string("Shape: ") +
            shape.name);

        const auto input =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.batch_size,
                    shape.input_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                11);

        const auto grad_output =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.batch_size,
                    shape.output_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                33);

        kl::Tensor actual_grad_weights(
            kl::Shape{
                shape.output_features,
                shape.input_features},
            kl::DType::Float32,
            kl::Device::rocm());

        kl::backward_linear_grad_weights_rocm_float32(
            input,
            grad_output,
            actual_grad_weights);

        kl::Tensor expected_grad_weights(
            actual_grad_weights.shape(), actual_grad_weights.dtype(), actual_grad_weights.device());
        auto reference = kl::test::prepareHipblasLtLinearGradWeightsFloat32(input, grad_output, expected_grad_weights);
        reference.run();

        EXPECT_TRUE(kl::test::tensorCompare(
            expected_grad_weights,
            actual_grad_weights,
            options::float32_absolute_tolerance,
            options::float32_relative_tolerance,
            kl::test::options::tensor_compare::max_mismatch_ratio));
    }

    void runGradInputBenchmark(
        const options::Shape &shape)
    {
        const auto weights =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.output_features,
                    shape.input_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                22);

        const auto grad_output =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.batch_size,
                    shape.output_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                33);

        kl::Tensor kerneloom_grad_input(
            kl::Shape{
                shape.batch_size,
                shape.input_features},
            kl::DType::Float32,
            kl::Device::rocm());

        kl::Tensor hipblaslt_grad_input(
            kl::Shape{
                shape.batch_size,
                shape.input_features},
            kl::DType::Float32,
            kl::Device::rocm());

        auto reference = kl::test::prepareHipblasLtLinearGradInputFloat32(
            weights, grad_output, hipblaslt_grad_input);

        const double kerneloom_ms =
            kl::test::benchmarkGpu(
                kl::Device::rocm(),
                options::warmup_iterations,
                options::measured_iterations,
                kl::test::options::benchmark::print_each_iteration,
                "Kerneloom ROCm",
                [&]()
                {
                    kl::backward_linear_grad_input_rocm_float32(
                        weights,
                        grad_output,
                        kerneloom_grad_input);
                });

        const double hipblaslt_ms =
            kl::test::benchmarkGpu(
                kl::Device::rocm(),
                options::warmup_iterations,
                options::measured_iterations,
                kl::test::options::benchmark::print_each_iteration,
                "hipBLASLt",
                [&]()
                {
                    reference.run();
                });

        const std::string benchmark_name =
            std::string("Linear Backward Grad Input ROCm Float32 ") +
            shape.name;

        kl::test::printBenchmarkComparison(
            benchmark_name.c_str(),
            "Kerneloom ROCm",
            kerneloom_ms,
            "hipBLASLt",
            hipblaslt_ms);
    }

    void runGradWeightsBenchmark(
        const options::Shape &shape)
    {
        const auto input =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.batch_size,
                    shape.input_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                11);

        const auto grad_output =
            kl::test::makeRandomTensor(
                kl::Shape{
                    shape.batch_size,
                    shape.output_features},
                kl::DType::Float32,
                kl::Device::rocm(),
                -1.0,
                1.0,
                33);

        kl::Tensor kerneloom_grad_weights(
            kl::Shape{
                shape.output_features,
                shape.input_features},
            kl::DType::Float32,
            kl::Device::rocm());

        kl::Tensor hipblaslt_grad_weights(
            kl::Shape{
                shape.output_features,
                shape.input_features},
            kl::DType::Float32,
            kl::Device::rocm());

        auto reference = kl::test::prepareHipblasLtLinearGradWeightsFloat32(
            input, grad_output, hipblaslt_grad_weights);

        const double kerneloom_ms =
            kl::test::benchmarkGpu(
                kl::Device::rocm(),
                options::warmup_iterations,
                options::measured_iterations,
                kl::test::options::benchmark::print_each_iteration,
                "Kerneloom ROCm",
                [&]()
                {
                    kl::backward_linear_grad_weights_rocm_float32(
                        input,
                        grad_output,
                        kerneloom_grad_weights);
                });

        const double hipblaslt_ms =
            kl::test::benchmarkGpu(
                kl::Device::rocm(),
                options::warmup_iterations,
                options::measured_iterations,
                kl::test::options::benchmark::print_each_iteration,
                "hipBLASLt",
                [&]()
                {
                    reference.run();
                });

        const std::string benchmark_name =
            std::string("Linear Backward Grad Weights ROCm Float32 ") +
            shape.name;

        kl::test::printBenchmarkComparison(
            benchmark_name.c_str(),
            "Kerneloom ROCm",
            kerneloom_ms,
            "hipBLASLt",
            hipblaslt_ms);
    }

    void runBackwardWithBias(const options::Shape &shape, bool benchmark)
    {
        SCOPED_TRACE(shape.name);
        const auto device = kl::Device::rocm();
        const auto dtype = kl::DType::Float32;
        const kl::Shape input_shape{shape.batch_size, shape.input_features};
        const kl::Shape weights_shape{shape.output_features, shape.input_features};
        const kl::Shape bias_shape{shape.output_features};
        const auto input = kl::test::makeRandomTensor(input_shape, dtype, device, -1.0, 1.0, 11);
        const auto weights = kl::test::makeRandomTensor(weights_shape, dtype, device, -1.0, 1.0, 22);
        const auto grad_output = kl::test::makeRandomTensor(
            {shape.batch_size, shape.output_features}, dtype, device, -1.0, 1.0, 33);
        const auto ones = kl::test::makeOnesFloat32(shape.batch_size, device);

        kl::Tensor grad_input(input_shape, dtype, device);
        kl::Tensor grad_weights(weights_shape, dtype, device);
        kl::Tensor grad_bias(bias_shape, dtype, device);
        kl::Tensor expected_input(input_shape, dtype, device);
        kl::Tensor expected_weights(weights_shape, dtype, device);
        kl::Tensor expected_bias(bias_shape, dtype, device);
        auto reference_input = kl::test::prepareHipblasLtLinearGradInputFloat32(
            weights, grad_output, expected_input);
        auto reference_weights = kl::test::prepareHipblasLtLinearGradWeightsFloat32(
            input, grad_output, expected_weights);
        auto reference_bias = kl::test::prepareHipblasLtLinearGradBiasFloat32(
            grad_output, ones, expected_bias);

        const auto kernel = [&]
        {
            kl::backward_linear(input, weights, grad_output, grad_input, grad_weights, &grad_bias);
        };
        const auto reference = [&]
        {
            reference_input.run();
            reference_weights.run();
            reference_bias.run();
        };

        if (benchmark)
        {
            const bool print_each_iteration = kl::test::options::benchmark::print_each_iteration;
            const double kerneloom_ms = kl::test::benchmarkGpu(
                device, options::warmup_iterations, options::measured_iterations,
                print_each_iteration, "Kerneloom ROCm", kernel);
            const double hipblaslt_ms = kl::test::benchmarkGpu(
                device, options::warmup_iterations, options::measured_iterations,
                print_each_iteration, "hipBLASLt", reference);
            const std::string name = std::string("Linear Backward ROCm Float32 With Fused Bias ") + shape.name;
            kl::test::printBenchmarkComparison(name.c_str(), "Kerneloom ROCm", kerneloom_ms, "hipBLASLt", hipblaslt_ms);
            return;
        }

        kernel();
        reference();
        const auto matches = [](const kl::Tensor &expected, const kl::Tensor &actual)
        {
            return kl::test::tensorCompare(expected, actual,
                options::float32_absolute_tolerance, options::float32_relative_tolerance,
                kl::test::options::tensor_compare::max_mismatch_ratio);
        };
        EXPECT_TRUE(matches(expected_input, grad_input)) << "Input gradient";
        EXPECT_TRUE(matches(expected_weights, grad_weights)) << "Weight gradient";
        EXPECT_TRUE(matches(expected_bias, grad_bias)) << "Bias gradient";
    }

}

TEST(LinearBackwardRocmFloat32, GradInputMatchesHipBLASLt)
{
    for (const auto &shape : options::validation_shapes)
    {
        runGradInputCorrectness(
            shape);
    }
}

TEST(LinearBackwardRocmFloat32, GradWeightsMatchesHipBLASLt)
{
    for (const auto &shape : options::validation_shapes)
    {
        runGradWeightsCorrectness(
            shape);
    }
}

TEST(LinearBackwardRocmFloat32, BackwardWithFusedBiasMatchesHipBLASLt)
{
    for (const auto &shape : options::validation_shapes)
    {
        runBackwardWithBias(shape, false);
    }
}

TEST(LinearBackwardRocmFloat32, GradInputBenchmarkAgainstHipBLASLt)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.includesInputAndWeights())
        {
            runGradInputBenchmark(benchmark.shape);
        }
    }
}

TEST(LinearBackwardRocmFloat32, GradWeightsBenchmarkAgainstHipBLASLt)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.includesInputAndWeights())
        {
            runGradWeightsBenchmark(benchmark.shape);
        }
    }
}

TEST(LinearBackwardRocmFloat32, BackwardWithFusedBiasBenchmarkAgainstHipBLASLt)
{
    for (const auto &benchmark : options::benchmark_shapes)
    {
        if (benchmark.includesInputAndWeights() && benchmark.includesBias())
        {
            runBackwardWithBias(benchmark.shape, true);
        }
    }
}

#endif // KL_ENABLE_ROCM
