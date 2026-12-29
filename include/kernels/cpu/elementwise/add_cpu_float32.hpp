#ifndef KL_ADD_CPU_FLOAT32_HPP
#define KL_ADD_CPU_FLOAT32_HPP

#include <core/tensor.hpp>

namespace kl
{

    void add_cpu_float32(
        const Tensor &lhs,
        const Tensor &rhs,
        Tensor &output);

}

#endif // KL_ADD_CPU_FLOAT32_HPP
