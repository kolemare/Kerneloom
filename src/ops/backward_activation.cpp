#include <ops/backward_activation.hpp>

#include <backend/backend.hpp>
#include <ops/validation/backward_activation_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/activation/backward_relu_cpu_float32.hpp>
#include <kernels/cpu/activation/backward_sigmoid_cpu_float32.hpp>
#include <kernels/cpu/activation/backward_softmax_cpu_float32.hpp>
#include <kernels/cpu/activation/backward_tanh_cpu_float32.hpp>
#endif

#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/activation/backward_relu_cuda_float32.cuh>
#include <kernels/cuda/activation/backward_sigmoid_cuda_float32.cuh>
#include <kernels/cuda/activation/backward_softmax_cuda_float32.cuh>
#include <kernels/cuda/activation/backward_tanh_cuda_float32.cuh>
#endif

#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/activation/backward_relu_rocm_float32.hiph>
#include <kernels/rocm/activation/backward_sigmoid_rocm_float32.hiph>
#include <kernels/rocm/activation/backward_softmax_rocm_float32.hiph>
#include <kernels/rocm/activation/backward_tanh_rocm_float32.hiph>
#endif

#include <stdexcept>

namespace kl
{

    void backward_activation_unchecked(
        const Tensor &activation_output,
        Tensor &grad,
        ActivationType type)
    {
        const DeviceType device_type = activation_output.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            switch (type)
            {
            case ActivationType::ReLU:
                backward_relu_cpu_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Sigmoid:
                backward_sigmoid_cpu_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Tanh:
                backward_tanh_cpu_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Softmax:
                backward_softmax_cpu_float32(
                    activation_output,
                    grad);
                return;

            default:
                throw std::runtime_error(
                    "unknown ActivationType in CPU backward_activation");
            }
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            switch (type)
            {
            case ActivationType::ReLU:
                backward_relu_cuda_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Sigmoid:
                backward_sigmoid_cuda_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Tanh:
                backward_tanh_cuda_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Softmax:
                backward_softmax_cuda_float32(
                    activation_output,
                    grad);
                return;

            default:
                throw std::runtime_error(
                    "unknown ActivationType in CUDA backward_activation");
            }
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            switch (type)
            {
            case ActivationType::ReLU:
                backward_relu_rocm_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Sigmoid:
                backward_sigmoid_rocm_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Tanh:
                backward_tanh_rocm_float32(
                    activation_output,
                    grad);
                return;

            case ActivationType::Softmax:
                backward_softmax_rocm_float32(
                    activation_output,
                    grad);
                return;

            default:
                throw std::runtime_error(
                    "unknown ActivationType in ROCm backward_activation");
            }
#endif

        default:
            detail::throw_backend_unavailable(device_type, "backward_activation");
        }
    }

    void backward_activation(
        const Tensor &activation_output,
        Tensor &grad,
        ActivationType type)
    {
        validate_backward_activation_inputs(
            activation_output,
            grad,
            type);

        backward_activation_unchecked(
            activation_output,
            grad,
            type);
    }

}
