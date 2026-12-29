#include <ops/batchnorm2d.hpp>

#include <backend/backend.hpp>
#include <ops/validation/batchnorm2d_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/normalization/batchnorm2d_cpu_float32.hpp>
#endif
#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/normalization/batchnorm2d_cuda_float32.cuh>
#endif
#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/normalization/batchnorm2d_rocm_float32.hiph>
#endif

namespace kl
{

    void batchnorm2d_unchecked(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, Tensor &output,
        const BatchNorm2dOptions &options)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            batchnorm2d_cpu_float32(input, scale, bias, running_mean, running_variance, output, options.epsilon);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            batchnorm2d_cuda_float32(input, scale, bias, running_mean, running_variance, output, options.epsilon);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            batchnorm2d_rocm_float32(input, scale, bias, running_mean, running_variance, output, options.epsilon);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "batchnorm2d");
        }
    }

    void batchnorm2d(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, Tensor &output,
        const BatchNorm2dOptions &options)
    {
        validate_batchnorm2d_inputs(input, scale, bias, running_mean, running_variance, output, options);
        batchnorm2d_unchecked(input, scale, bias, running_mean, running_variance, output, options);
    }

    void batchnorm2d_training_unchecked(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        Tensor &running_mean, Tensor &running_variance, Tensor &saved_mean, Tensor &saved_inverse_std,
        Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options,
        bool update_running_statistics)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            batchnorm2d_training_cpu_float32(
                input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
                output, valid_samples, options, update_running_statistics);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            batchnorm2d_training_cuda_float32(
                input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
                output, valid_samples, options, update_running_statistics);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            batchnorm2d_training_rocm_float32(
                input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
                output, valid_samples, options, update_running_statistics);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "batchnorm2d_training");
        }
    }

    void batchnorm2d_training(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        Tensor &running_mean, Tensor &running_variance, Tensor &saved_mean, Tensor &saved_inverse_std,
        Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options,
        bool update_running_statistics)
    {
        validate_batchnorm2d_training_inputs(
            input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
            output, valid_samples, options);
        batchnorm2d_training_unchecked(
            input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
            output, valid_samples, options, update_running_statistics);
    }

    void backward_batchnorm2d_unchecked(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        Tensor &grad_input, Tensor &grad_scale, Tensor &grad_bias, std::size_t valid_samples)
    {
        const DeviceType device_type = input.device().type();
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            backward_batchnorm2d_cpu_float32(
                input, scale, grad_output, saved_mean, saved_inverse_std,
                grad_input, grad_scale, grad_bias, valid_samples);
            return;
#endif

#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            backward_batchnorm2d_cuda_float32(
                input, scale, grad_output, saved_mean, saved_inverse_std,
                grad_input, grad_scale, grad_bias, valid_samples);
            return;
#endif

#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            backward_batchnorm2d_rocm_float32(
                input, scale, grad_output, saved_mean, saved_inverse_std,
                grad_input, grad_scale, grad_bias, valid_samples);
            return;
#endif

        default:
            detail::throw_backend_unavailable(device_type, "backward_batchnorm2d");
        }
    }

    void backward_batchnorm2d(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        Tensor &grad_input, Tensor &grad_scale, Tensor &grad_bias, std::size_t valid_samples)
    {
        validate_backward_batchnorm2d_inputs(
            input, scale, grad_output, saved_mean, saved_inverse_std,
            grad_input, grad_scale, grad_bias, valid_samples);
        backward_batchnorm2d_unchecked(
            input, scale, grad_output, saved_mean, saved_inverse_std,
            grad_input, grad_scale, grad_bias, valid_samples);
    }

}
