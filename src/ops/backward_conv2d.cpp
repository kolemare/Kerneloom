#include <ops/backward_conv2d.hpp>

#include <backend/backend.hpp>
#include <ops/validation/backward_conv2d_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/conv2d/backward_conv2d_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/conv2d/backward_conv2d_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/conv2d/backward_conv2d_rocm_float32.hiph>
#endif

namespace kl
{

    void backward_conv2d_unchecked(
        const Tensor &input,
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input,
        Tensor &grad_weights,
        Tensor *grad_bias,
        const Conv2dOptions &options)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            backward_conv2d_cpu_float32(
                input,
                weights,
                grad_output,
                grad_input,
                grad_weights,
                grad_bias,
                options);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            backward_conv2d_cuda_float32(
                input,
                weights,
                grad_output,
                grad_input,
                grad_weights,
                grad_bias,
                options);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            backward_conv2d_rocm_float32(
                input,
                weights,
                grad_output,
                grad_input,
                grad_weights,
                grad_bias,
                options);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "backward_conv2d");
        }
    }

    void backward_conv2d(
        const Tensor &input,
        const Tensor &weights,
        const Tensor &grad_output,
        Tensor &grad_input,
        Tensor &grad_weights,
        Tensor *grad_bias,
        const Conv2dOptions &options)
    {
        validate_backward_conv2d_inputs(
            input,
            weights,
            grad_output,
            grad_input,
            grad_weights,
            grad_bias,
            options);

        backward_conv2d_unchecked(
            input,
            weights,
            grad_output,
            grad_input,
            grad_weights,
            grad_bias,
            options);
    }

}
