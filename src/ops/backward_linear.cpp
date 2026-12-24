#include <ops/backward_linear.hpp>

#include <backend/backend.hpp>
#include <ops/validation/backward_linear_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/linear/backward_linear_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/linear/backward_linear_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/linear/backward_linear_rocm_float32.hiph>
#endif

namespace kl
{

    void backward_linear_unchecked(
        const Tensor &input,
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input,
        Tensor &grad_weights,
        Tensor *grad_bias)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            backward_linear_cpu_float32(
                input,
                weights,
                grad_output,
                grad_input,
                grad_weights,
                grad_bias);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            backward_linear_cuda_float32(
                input,
                weights,
                grad_output,
                grad_input,
                grad_weights,
                grad_bias);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            backward_linear_rocm_float32(
                input,
                weights,
                grad_output,
                grad_input,
                grad_weights,
                grad_bias);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "backward_linear");
        }
    }

    void backward_linear(
        const Tensor &input,
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input,
        Tensor &grad_weights,
        Tensor *grad_bias)
    {
        validate_backward_linear_inputs(
            input,
            weights,
            grad_output,
            grad_input,
            grad_weights,
            grad_bias);

        backward_linear_unchecked(
            input,
            weights,
            grad_output,
            grad_input,
            grad_weights,
            grad_bias);
    }

}
