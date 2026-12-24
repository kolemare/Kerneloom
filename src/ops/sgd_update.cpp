#include <ops/sgd_update.hpp>

#include <backend/backend.hpp>
#include <ops/validation/sgd_update_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/optimizers/sgd_update_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/optimizers/sgd_update_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/optimizers/sgd_update_rocm_float32.hiph>
#endif

namespace kl
{

    void sgd_update_unchecked(
        Tensor &value,
        const Tensor &grad,
        float learning_rate)
    {
        const DeviceType device_type = value.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            sgd_update_cpu_float32(
                value,
                grad,
                learning_rate);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            sgd_update_cuda_float32(
                value,
                grad,
                learning_rate);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            sgd_update_rocm_float32(
                value,
                grad,
                learning_rate);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "sgd_update");
        }
    }

    void sgd_update(
        Tensor &value,
        const Tensor &grad,
        float learning_rate)
    {
        validate_sgd_update_inputs(
            value,
            grad);

        sgd_update_unchecked(
            value,
            grad,
            learning_rate);
    }

}
