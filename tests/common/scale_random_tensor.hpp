#ifndef KL_TEST_SCALE_RANDOM_TENSOR_HPP
#define KL_TEST_SCALE_RANDOM_TENSOR_HPP

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)

#include <cstddef>

namespace kl::test::detail
{

    static __global__ void scaleRandomFloat32Kernel(
        float *__restrict__ data,
        std::size_t size,
        float min_value,
        float range)
    {
        const std::size_t index =
            static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (index < size)
        {
            data[index] = min_value + data[index] * range;
        }
    }

}

#endif

#endif // KL_TEST_SCALE_RANDOM_TENSOR_HPP
