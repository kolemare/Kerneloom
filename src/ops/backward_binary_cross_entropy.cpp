#include <ops/backward_binary_cross_entropy.hpp>

#include <backend/backend.hpp>
#include <ops/validation/backward_binary_cross_entropy_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/losses/backward_binary_cross_entropy_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/losses/backward_binary_cross_entropy_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/losses/backward_binary_cross_entropy_rocm_float32.hiph>
#endif

namespace kl
{

    void backward_binary_cross_entropy_unchecked(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &grad_prediction,
        Reduction reduction)
    {
        backward_binary_cross_entropy_unchecked(
            prediction,
            target,
            grad_prediction,
            reduction,
            prediction.shape()[0]);
    }

    void backward_binary_cross_entropy_unchecked(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &grad_prediction,
        Reduction reduction,
        std::size_t valid_sample_count)
    {
        const DeviceType device_type = prediction.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            backward_binary_cross_entropy_cpu_float32(
                prediction,
                target,
                grad_prediction,
                reduction,
                valid_sample_count);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            backward_binary_cross_entropy_cuda_float32(
                prediction,
                target,
                grad_prediction,
                reduction,
                valid_sample_count);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            backward_binary_cross_entropy_rocm_float32(
                prediction,
                target,
                grad_prediction,
                reduction,
                valid_sample_count);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "backward_binary_cross_entropy");
        }
    }

    void backward_binary_cross_entropy(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &grad_prediction,
        Reduction reduction)
    {
        backward_binary_cross_entropy(
            prediction,
            target,
            grad_prediction,
            reduction,
            prediction.shape()[0]);
    }

    void backward_binary_cross_entropy(
        const Tensor &prediction,
        const Tensor &target,
        Tensor &grad_prediction,
        Reduction reduction,
        std::size_t valid_sample_count)
    {
        validate_backward_binary_cross_entropy_inputs(
            prediction,
            target,
            grad_prediction,
            reduction,
            valid_sample_count);

        backward_binary_cross_entropy_unchecked(
            prediction,
            target,
            grad_prediction,
            reduction,
            valid_sample_count);
    }

}
