#include <ops/add.hpp>

#include <backend/backend.hpp>
#include <ops/validation/add_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/elementwise/add_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/elementwise/add_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/elementwise/add_rocm_float32.hiph>
#endif

namespace kl
{

    void add_unchecked(const Tensor &lhs, const Tensor &rhs, Tensor &output)
    {
        const DeviceType device_type = lhs.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            add_cpu_float32(lhs, rhs, output);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            add_cuda_float32(lhs, rhs, output);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            add_rocm_float32(lhs, rhs, output);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "add");
        }
    }

    void add(const Tensor &lhs, const Tensor &rhs, Tensor &output)
    {
        validate_add_inputs(lhs, rhs, output);
        add_unchecked(lhs, rhs, output);
    }

}
