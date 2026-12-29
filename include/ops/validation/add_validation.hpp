#ifndef KL_ADD_VALIDATION_HPP
#define KL_ADD_VALIDATION_HPP

#include <core/tensor.hpp>

namespace kl
{

    void validate_add_inputs(
        const Tensor &lhs,
        const Tensor &rhs,
        const Tensor &output);

}

#endif // KL_ADD_VALIDATION_HPP
