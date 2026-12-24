#include <ops/conv2d.hpp>

#include <backend/backend.hpp>
#include <ops/validation/conv2d_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/conv2d/conv2d_cpu_float32_general.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/conv2d/conv2d_cuda_float32_general.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/conv2d/conv2d_rocm_float32_general.hiph>
#endif

namespace kl
{

    void conv2d_unchecked(
        const Tensor &input,
        const Tensor &kernels,
        const Tensor *bias,
        Tensor &result,
        const Conv2dOptions &options)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            conv2d_cpu_float32_general(
                input,
                kernels,
                bias,
                result,
                options);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            conv2d_cuda_float32_general(
                input,
                kernels,
                bias,
                result,
                options);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            conv2d_rocm_float32_general(
                input,
                kernels,
                bias,
                result,
                options);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "conv2d");
        }
    }

    void conv2d(
        const Tensor &input,
        const Tensor &kernels,
        const Tensor *bias,
        Tensor &result,
        const Conv2dOptions &options)
    {
        validate_conv2d_inputs(
            input,
            kernels,
            bias,
            result,
            options);

        conv2d_unchecked(
            input,
            kernels,
            bias,
            result,
            options);
    }

}
