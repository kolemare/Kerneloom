#include <ops/avgpool2d.hpp>

#include <backend/backend.hpp>
#include <ops/validation/avgpool2d_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/pooling/avgpool2d_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/pooling/avgpool2d_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/pooling/avgpool2d_rocm_float32.hiph>
#endif

namespace kl
{

    void avgpool2d_unchecked(
        const Tensor &input,
        Tensor &result,
        const Pooling2dOptions &options)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            avgpool2d_cpu_float32(
                input,
                result,
                options);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            avgpool2d_cuda_float32(
                input,
                result,
                options);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            avgpool2d_rocm_float32(
                input,
                result,
                options);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "avgpool2d");
        }
    }

    void avgpool2d(
        const Tensor &input,
        Tensor &result,
        const Pooling2dOptions &options)
    {
        validate_avgpool2d_inputs(
            input,
            result,
            options);

        avgpool2d_unchecked(
            input,
            result,
            options);
    }

}
