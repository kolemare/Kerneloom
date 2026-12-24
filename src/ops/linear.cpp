#include <ops/linear.hpp>

#include <backend/backend.hpp>
#include <ops/validation/linear_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/linear/linear_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/linear/linear_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/linear/linear_rocm_float32.hiph>
#endif

namespace kl
{

    void linear_unchecked(
        const Tensor &input,
        const Tensor &weights,
        const Tensor *bias,
        Tensor &result)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            linear_cpu_float32(
                input,
                weights,
                bias,
                result);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            linear_cuda_float32(
                input,
                weights,
                bias,
                result);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            linear_rocm_float32(
                input,
                weights,
                bias,
                result);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "linear");
        }
    }

    void linear(
        const Tensor &input,
        const Tensor &weights,
        const Tensor *bias,
        Tensor &result)
    {
        validate_linear_inputs(
            input,
            weights,
            bias,
            result);

        linear_unchecked(
            input,
            weights,
            bias,
            result);
    }

}
