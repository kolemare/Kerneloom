#include <ops/maxpool2d.hpp>

#include <backend/backend.hpp>
#include <ops/validation/maxpool2d_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/pooling/maxpool2d_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/pooling/maxpool2d_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/pooling/maxpool2d_rocm_float32.hiph>
#endif

namespace kl
{

    void maxpool2d_unchecked(
        const Tensor &input,
        Tensor &result,
        const Pooling2dOptions &options)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            maxpool2d_cpu_float32(
                input,
                result,
                options);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            maxpool2d_cuda_float32(
                input,
                result,
                options);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            maxpool2d_rocm_float32(
                input,
                result,
                options);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "maxpool2d");
        }
    }

    void maxpool2d(
        const Tensor &input,
        Tensor &result,
        const Pooling2dOptions &options)
    {
        validate_maxpool2d_inputs(
            input,
            result,
            options);

        maxpool2d_unchecked(
            input,
            result,
            options);
    }

}
