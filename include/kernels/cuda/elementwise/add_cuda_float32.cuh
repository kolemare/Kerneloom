#ifndef KL_ADD_CUDA_FLOAT32_CUH
#define KL_ADD_CUDA_FLOAT32_CUH

#include <core/tensor.hpp>

namespace kl
{

    void add_cuda_float32(
        const Tensor &lhs,
        const Tensor &rhs,
        Tensor &output);

}

#endif // KL_ADD_CUDA_FLOAT32_CUH
