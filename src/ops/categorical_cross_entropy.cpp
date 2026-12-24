#include <ops/categorical_cross_entropy.hpp>

#include <backend/backend.hpp>
#include <ops/validation/categorical_cross_entropy_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/losses/categorical_cross_entropy_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/losses/categorical_cross_entropy_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/losses/categorical_cross_entropy_rocm_float32.hiph>
#endif

namespace kl
{

    void categorical_cross_entropy_unchecked(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &result,
        Reduction reduction)
    {
        categorical_cross_entropy_unchecked(
            prediction,
            target,
            result,
            reduction,
            prediction.shape()[0]);
    }

    void categorical_cross_entropy_unchecked(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &result,
        Reduction reduction,
        std::size_t valid_sample_count)
    {
        const DeviceType device_type = prediction.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            categorical_cross_entropy_cpu_float32(
                prediction,
                target,
                result,
                reduction,
                valid_sample_count);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            categorical_cross_entropy_cuda_float32(
                prediction,
                target,
                result,
                reduction,
                valid_sample_count);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            categorical_cross_entropy_rocm_float32(
                prediction,
                target,
                result,
                reduction,
                valid_sample_count);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "categorical_cross_entropy");
        }
    }

    void categorical_cross_entropy(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &result,
        Reduction reduction)
    {
        categorical_cross_entropy(
            prediction,
            target,
            result,
            reduction,
            prediction.shape()[0]);
    }

    void categorical_cross_entropy(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &result,
        Reduction reduction,
        std::size_t valid_sample_count)
    {
        validate_categorical_cross_entropy_inputs(
            prediction,
            target,
            result,
            reduction,
            valid_sample_count);

        categorical_cross_entropy_unchecked(
            prediction,
            target,
            result,
            reduction,
            valid_sample_count);
    }

}
