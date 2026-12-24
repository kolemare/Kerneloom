#include <ops/mse_loss.hpp>

#include <backend/backend.hpp>
#include <ops/validation/mse_loss_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/losses/mse_loss_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/losses/mse_loss_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/losses/mse_loss_rocm_float32.hiph>
#endif

namespace kl
{

    void mse_loss_unchecked(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &result,
        Reduction reduction)
    {
        mse_loss_unchecked(
            prediction,
            target,
            result,
            reduction,
            prediction.shape()[0]);
    }

    void mse_loss_unchecked(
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
            mse_loss_cpu_float32(
                prediction,
                target,
                result,
                reduction,
                valid_sample_count);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            mse_loss_cuda_float32(
                prediction,
                target,
                result,
                reduction,
                valid_sample_count);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            mse_loss_rocm_float32(
                prediction,
                target,
                result,
                reduction,
                valid_sample_count);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "mse_loss");
        }
    }

    void mse_loss(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &result,
        Reduction reduction)
    {
        mse_loss(
            prediction,
            target,
            result,
            reduction,
            prediction.shape()[0]);
    }

    void mse_loss(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &result,
        Reduction reduction,
        std::size_t valid_sample_count)
    {
        validate_mse_loss_inputs(
            prediction,
            target,
            result,
            reduction,
            valid_sample_count);

        mse_loss_unchecked(
            prediction,
            target,
            result,
            reduction,
            valid_sample_count);
    }

}
