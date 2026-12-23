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

#include <kernels/rocm/linear/backward_linear_grad_bias_rocm_float32.hiph>
#include <kernels/rocm/linear/backward_linear_grad_input_rocm_float32.hiph>
#include <kernels/rocm/linear/backward_linear_grad_weights_rocm_float32.hiph>

#include <cstddef>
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

    void runGradBiasCorrectness(
        const options::BiasShape &shape)
    {
        SCOPED_TRACE(
            std::string("Shape: ") +
            shape.name);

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

        kl::Tensor actual_grad_bias(
            kl::Shape{
                shape.output_features},
            kl::DType::Float32,
            kl::Device::rocm());

        kl::backward_linear_grad_bias_rocm_float32(
            grad_output,
            actual_grad_bias);

        const auto ones = kl::test::makeOnesFloat32(shape.batch_size, kl::Device::rocm());
        kl::Tensor expected_grad_bias(
            actual_grad_bias.shape(), actual_grad_bias.dtype(), actual_grad_bias.device());
        auto reference = kl::test::prepareHipblasLtLinearGradBiasFloat32(grad_output, ones, expected_grad_bias);
        reference.run();

        EXPECT_TRUE(kl::test::tensorCompare(
            expected_grad_bias,
            actual_grad_bias,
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

        EXPECT_TRUE(kl::test::tensorCompare(
            hipblaslt_grad_input,
            kerneloom_grad_input,
            options::float32_absolute_tolerance,
            options::float32_relative_tolerance,
            kl::test::options::tensor_compare::max_mismatch_ratio));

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

        EXPECT_TRUE(kl::test::tensorCompare(
            hipblaslt_grad_weights,
            kerneloom_grad_weights,
            options::float32_absolute_tolerance,
            options::float32_relative_tolerance,
            kl::test::options::tensor_compare::max_mismatch_ratio));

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

    void runGradBiasBenchmark(
        const options::BiasShape &shape)
    {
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

        kl::Tensor kerneloom_grad_bias(
            kl::Shape{
                shape.output_features},
            kl::DType::Float32,
            kl::Device::rocm());

        kl::Tensor hipblaslt_grad_bias(
            kl::Shape{
                shape.output_features},
            kl::DType::Float32,
            kl::Device::rocm());

        const auto ones =
            kl::test::makeOnesFloat32(shape.batch_size, kl::Device::rocm());

        auto reference = kl::test::prepareHipblasLtLinearGradBiasFloat32(
            grad_output, ones, hipblaslt_grad_bias);

        const double kerneloom_ms =
            kl::test::benchmarkGpu(
                kl::Device::rocm(),
                options::warmup_iterations,
                options::measured_iterations,
                kl::test::options::benchmark::print_each_iteration,
                "Kerneloom ROCm",
                [&]()
                {
                    kl::backward_linear_grad_bias_rocm_float32(
                        grad_output,
                        kerneloom_grad_bias);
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

        EXPECT_TRUE(kl::test::tensorCompare(
            hipblaslt_grad_bias,
            kerneloom_grad_bias,
            options::float32_absolute_tolerance,
            options::float32_relative_tolerance,
            kl::test::options::tensor_compare::max_mismatch_ratio));

        const std::string benchmark_name =
            std::string("Linear Backward Grad Bias ROCm Float32 ") +
            shape.name;

        kl::test::printBenchmarkComparison(
            benchmark_name.c_str(),
            "Kerneloom ROCm",
            kerneloom_ms,
            "hipBLASLt",
            hipblaslt_ms);
    }

}

TEST(LinearBackwardRocmFloat32, GradInputMatchesHipBLASLt)
{
    for (const auto &shape : options::correctness_shapes)
    {
        runGradInputCorrectness(
            shape);
    }
}

TEST(LinearBackwardRocmFloat32, GradWeightsMatchesHipBLASLt)
{
    for (const auto &shape : options::correctness_shapes)
    {
        runGradWeightsCorrectness(
            shape);
    }
}

TEST(LinearBackwardRocmFloat32, GradBiasMatchesHipBLASLt)
{
    for (const auto &shape : options::grad_bias_correctness_shapes)
    {
        runGradBiasCorrectness(
            shape);
    }
}

TEST(LinearBackwardRocmFloat32, GradInputBenchmarkAgainstHipBLASLt)
{
    for (const auto &shape : options::benchmark_shapes)
    {
        runGradInputBenchmark(
            shape);
    }
}

TEST(LinearBackwardRocmFloat32, GradWeightsBenchmarkAgainstHipBLASLt)
{
    for (const auto &shape : options::benchmark_shapes)
    {
        runGradWeightsBenchmark(
            shape);
    }
}

TEST(LinearBackwardRocmFloat32, GradBiasBenchmarkAgainstHipBLASLt)
{
    for (const auto &shape : options::grad_bias_benchmark_shapes)
    {
        runGradBiasBenchmark(
            shape);
    }
}

#endif // KL_ENABLE_ROCM
