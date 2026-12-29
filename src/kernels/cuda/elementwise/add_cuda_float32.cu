#include <kernels/cuda/elementwise/add_cuda_float32.cuh>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace kl
{
    namespace
    {
        __global__ void add_cuda_float32_kernel(
            const float *lhs, const float *rhs, float *output, std::size_t count)
        {
            const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

            for (std::size_t i = first; i < count; i += stride)
            {
                output[i] = lhs[i] + rhs[i];
            }
        }
    }

    void add_cuda_float32(const Tensor &lhs, const Tensor &rhs, Tensor &output)
    {
        const std::size_t count = output.numel();
        if (count == 0)
        {
            return;
        }

        constexpr unsigned int threads_per_block = 256;
        constexpr std::size_t max_blocks = 65535;
        const auto blocks = static_cast<unsigned int>(
            std::min((count - 1) / threads_per_block + 1, max_blocks));

        add_cuda_float32_kernel<<<blocks, threads_per_block>>>(
            static_cast<const float *>(lhs.data()), static_cast<const float *>(rhs.data()),
            static_cast<float *>(output.data()), count);

        if (const auto error = cudaGetLastError(); error != cudaSuccess)
        {
            throw std::runtime_error(std::string("CUDA add kernel launch failed: ") + cudaGetErrorString(error));
        }
    }

}
