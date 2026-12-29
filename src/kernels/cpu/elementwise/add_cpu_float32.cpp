#include <kernels/cpu/elementwise/add_cpu_float32.hpp>

#include <backend/cpu/cpu_parallel.hpp>

#include <cstddef>

namespace kl
{

    void add_cpu_float32(const Tensor &lhs, const Tensor &rhs, Tensor &output)
    {
        const auto *left = static_cast<const float *>(lhs.data());
        const auto *right = static_cast<const float *>(rhs.data());
        auto *result = static_cast<float *>(output.data());

        cpu_parallel_for(0, output.numel(), [left, right, result](std::size_t begin, std::size_t end)
        {
            for (std::size_t i = begin; i < end; ++i)
            {
                result[i] = left[i] + right[i];
            }
        });
    }

}
