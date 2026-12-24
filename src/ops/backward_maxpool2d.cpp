#include <ops/backward_maxpool2d.hpp>

#include <backend/backend.hpp>
#include <ops/validation/backward_maxpool2d_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/pooling/backward_maxpool2d_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/pooling/backward_maxpool2d_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/pooling/backward_maxpool2d_rocm_float32.hiph>
#endif

namespace kl
{

    void backward_maxpool2d_unchecked(
        const Tensor &indices,
        const Tensor &grad_output,
        Tensor &grad_input)
    {
        const DeviceType device_type = grad_output.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            backward_maxpool2d_cpu_float32(
                indices,
                grad_output,
                grad_input);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            backward_maxpool2d_cuda_float32(
                indices,
                grad_output,
                grad_input);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            backward_maxpool2d_rocm_float32(
                indices,
                grad_output,
                grad_input);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "backward_maxpool2d");
        }
    }

    void backward_maxpool2d(
        const Tensor &indices,
        const Tensor &grad_output,
        Tensor &grad_input)
    {
        validate_backward_maxpool2d_inputs(
            indices,
            grad_output,
            grad_input);

        backward_maxpool2d_unchecked(
            indices,
            grad_output,
            grad_input);
    }

}
