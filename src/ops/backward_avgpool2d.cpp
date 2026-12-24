#include <ops/backward_avgpool2d.hpp>

#include <backend/backend.hpp>
#include <ops/validation/backward_avgpool2d_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/pooling/backward_avgpool2d_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/pooling/backward_avgpool2d_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/pooling/backward_avgpool2d_rocm_float32.hiph>
#endif

namespace kl
{

    void backward_avgpool2d_unchecked(
        const Tensor &grad_output,
        Tensor &grad_input,
        const Pooling2dOptions &options)
    {
        const DeviceType device_type = grad_output.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            backward_avgpool2d_cpu_float32(
                grad_output,
                grad_input,
                options);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            backward_avgpool2d_cuda_float32(
                grad_output,
                grad_input,
                options);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            backward_avgpool2d_rocm_float32(
                grad_output,
                grad_input,
                options);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "backward_avgpool2d");
        }
    }

    void backward_avgpool2d(
        const Tensor &grad_output,
        Tensor &grad_input,
        const Pooling2dOptions &options)
    {
        validate_backward_avgpool2d_inputs(
            grad_output,
            grad_input,
            options);

        backward_avgpool2d_unchecked(
            grad_output,
            grad_input,
            options);
    }

}
