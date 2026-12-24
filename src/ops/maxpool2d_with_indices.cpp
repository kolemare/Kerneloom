#include <ops/maxpool2d_with_indices.hpp>

#include <backend/backend.hpp>
#include <ops/validation/maxpool2d_with_indices_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/pooling/maxpool2d_with_indices_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/pooling/maxpool2d_with_indices_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/pooling/maxpool2d_with_indices_rocm_float32.hiph>
#endif

namespace kl
{

    void maxpool2d_with_indices_unchecked(
        const Tensor &input,
        Tensor &result,
        Tensor &indices,
        const Pooling2dOptions &options)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            maxpool2d_with_indices_cpu_float32(
                input,
                result,
                indices,
                options);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            maxpool2d_with_indices_cuda_float32(
                input,
                result,
                indices,
                options);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            maxpool2d_with_indices_rocm_float32(
                input,
                result,
                indices,
                options);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "maxpool2d_with_indices");
        }
    }

    void maxpool2d_with_indices(
        const Tensor &input,
        Tensor &result,
        Tensor &indices,
        const Pooling2dOptions &options)
    {
        validate_maxpool2d_with_indices_inputs(
            input,
            result,
            indices,
            options);

        maxpool2d_with_indices_unchecked(
            input,
            result,
            indices,
            options);
    }

}
