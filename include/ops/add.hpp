#ifndef KL_ADD_HPP
#define KL_ADD_HPP

#include <core/tensor.hpp>

namespace kl
{

    // Adds same-shaped row-major Float32 tensors on the same CPU or CUDA device.
    // Output may alias either input.
    void add(
        const Tensor &lhs,
        const Tensor &rhs,
        Tensor &output);

    void add_unchecked(
        const Tensor &lhs,
        const Tensor &rhs,
        Tensor &output);

}

#endif // KL_ADD_HPP
