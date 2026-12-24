#include <ops/adam_update.hpp>

#include <backend/backend.hpp>
#include <ops/validation/adam_update_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/optimizers/adam_update_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/optimizers/adam_update_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/optimizers/adam_update_rocm_float32.hiph>
#endif

namespace kl
{

    void adam_update_unchecked(
        Tensor &value,
        const Tensor &grad,
        Tensor &first_moment,
        Tensor &second_moment,
        float learning_rate,
        float beta1,
        float beta2,
        float epsilon,
        float beta1_power,
        float beta2_power)
    {
        const DeviceType device_type = value.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            adam_update_cpu_float32(
                value,
                grad,
                first_moment,
                second_moment,
                learning_rate,
                beta1,
                beta2,
                epsilon,
                beta1_power,
                beta2_power);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            adam_update_cuda_float32(
                value,
                grad,
                first_moment,
                second_moment,
                learning_rate,
                beta1,
                beta2,
                epsilon,
                beta1_power,
                beta2_power);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            adam_update_rocm_float32(
                value,
                grad,
                first_moment,
                second_moment,
                learning_rate,
                beta1,
                beta2,
                epsilon,
                beta1_power,
                beta2_power);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "adam_update");
        }
    }

    void adam_update(
        Tensor &value,
        const Tensor &grad,
        Tensor &first_moment,
        Tensor &second_moment,
        float learning_rate,
        float beta1,
        float beta2,
        float epsilon,
        float beta1_power,
        float beta2_power)
    {
        validate_adam_update_inputs(
            value,
            grad,
            first_moment,
            second_moment,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            beta1_power,
            beta2_power);

        adam_update_unchecked(
            value,
            grad,
            first_moment,
            second_moment,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            beta1_power,
            beta2_power);
    }

}
