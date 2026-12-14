#ifndef KL_TEST_CPU_ONEDNN_SUPPORT_HPP
#define KL_TEST_CPU_ONEDNN_SUPPORT_HPP

#include "common/benchmark_report.hpp"
#include "common/benchmark_timer.hpp"
#include "common/tensor_compare.hpp"
#include "common/tensor_factory.hpp"
#include "common/test_options.hpp"
#include "suites/cpu/vendor/onednn.hpp"

#include <gtest/gtest.h>

#include <utility>

namespace kl::test
{
    inline Tensor makeCpuFloatTensor(Shape shape, double lower, double upper, unsigned int seed)
    {
        return makeRandomTensor(std::move(shape), DType::Float32, Device::cpu(), lower, upper, seed);
    }

    template <typename Kernel, typename Reference>
    void benchmarkOneDnnComparison(
        const char *name, std::size_t warmup_iterations, std::size_t measured_iterations,
        const Kernel &kernel, const Reference &reference,
        const char *kernel_name = "Kerneloom CPU", const char *reference_name = oneDnnBenchmarkName().c_str())
    {
        const double kernel_ms = benchmarkDevice(Device::cpu(), warmup_iterations, measured_iterations,
            options::benchmark::print_each_iteration, kernel_name, kernel);
        const double reference_ms = benchmarkDevice(Device::cpu(), warmup_iterations, measured_iterations,
            options::benchmark::print_each_iteration, reference_name, reference);
        printBenchmarkComparison(name, kernel_name, kernel_ms, reference_name, reference_ms);
    }
}

#endif // KL_TEST_CPU_ONEDNN_SUPPORT_HPP
