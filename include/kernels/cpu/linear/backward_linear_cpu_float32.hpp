#ifndef KL_BACKWARD_LINEAR_CPU_FLOAT32_HPP
#define KL_BACKWARD_LINEAR_CPU_FLOAT32_HPP

#include <core/tensor.hpp>

namespace kl
{

    void backward_linear_grad_input_cpu_float32(
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input);

    void backward_linear_grad_weights_cpu_float32(
        const Tensor &input,
        const Tensor &grad_output,
        Tensor &grad_weights);

    void backward_linear_grad_bias_cpu_float32(
        const Tensor &grad_output,
        Tensor &grad_bias);

    void backward_linear_cpu_float32(
        const Tensor &input,
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input,
        Tensor &grad_weights,
        Tensor *grad_bias);

}

#endif // KL_BACKWARD_LINEAR_CPU_FLOAT32_HPP