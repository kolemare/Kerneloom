#include <ops/batchnorm2d.hpp>

#include <backend/backend.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/normalization/batchnorm2d_cpu_float32.hpp>
#endif
#if defined(KL_ENABLE_CUDA)
#include <kernels/cuda/normalization/batchnorm2d_cuda_float32.cuh>
#endif
#if defined(KL_ENABLE_ROCM)
#include <kernels/rocm/normalization/batchnorm2d_rocm_float32.hiph>
#endif

#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string_view>

namespace kl
{
    namespace
    {
        void validate_input(const Tensor &input, std::string_view operation)
        {
            detail::validate_batchnorm2d_device(input.device().type(), operation);
            if (input.dtype() != DType::Float32 || input.storage() != Storage::RowMajor ||
                input.rank() != 4 || input.numel() == 0)
            {
                throw std::invalid_argument("BatchNorm2d expects a nonempty Float32 row-major NCHW tensor");
            }
        }

        void validate_activation(const Tensor &input, const Tensor &other)
        {
            if (other.shape() != input.shape() || other.dtype() != DType::Float32 ||
                other.device().type() != input.device().type() || other.storage() != Storage::RowMajor)
            {
                throw std::invalid_argument(
                    "BatchNorm2d activations must have the same shape and device and be row-major Float32");
            }
        }

        void validate_channels(
            const Tensor &input, DType dtype, std::initializer_list<const Tensor *> tensors)
        {
            const Shape shape{input.shape()[1]};
            for (const Tensor *tensor : tensors)
            {
                if (tensor->shape() != shape || tensor->dtype() != dtype ||
                    tensor->device().type() != input.device().type() || tensor->storage() != Storage::RowMajor)
                {
                    throw std::invalid_argument("Invalid BatchNorm2d channel vector shape, dtype, device, or storage");
                }
            }
        }

        void validate_samples(const Shape &shape, std::size_t valid_samples)
        {
            if (valid_samples == 0 || valid_samples > shape[0])
            {
                throw std::invalid_argument("BatchNorm2d valid sample count must be within the batch size");
            }
            if (valid_samples == 1 && shape[2] == 1 && shape[3] == 1)
            {
                throw std::invalid_argument("BatchNorm2d training needs more than one value per channel");
            }
        }
    }

    void detail::validate_batchnorm2d_device(DeviceType device_type, std::string_view operation)
    {
        switch (device_type)
        {
#if defined(KL_ENABLE_CPU)
        case DeviceType::CPU:
            return;
#endif
#if defined(KL_ENABLE_CUDA)
        case DeviceType::CUDA:
            return;
#endif
#if defined(KL_ENABLE_ROCM)
        case DeviceType::ROCM:
            return;
#endif
        default:
            detail::throw_backend_unavailable(device_type, operation);
        }
    }

    void detail::validate_batchnorm2d_options(const BatchNorm2dOptions &options)
    {
        if (!std::isfinite(options.epsilon) || options.epsilon <= 0.0f)
        {
            throw std::invalid_argument("BatchNorm2d epsilon must be finite and positive");
        }
        if (!std::isfinite(options.momentum) || options.momentum < 0.0f || options.momentum > 1.0f)
        {
            throw std::invalid_argument("BatchNorm2d momentum must be between zero and one");
        }
    }

    void batchnorm2d(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, Tensor &output,
        const BatchNorm2dOptions &options)
    {
        validate_input(input, "batchnorm2d");
        detail::validate_batchnorm2d_options(options);
        validate_activation(input, output);
        validate_channels(input, DType::Float32, {&scale, &bias, &running_mean, &running_variance});
#if defined(KL_ENABLE_CUDA)
        if (input.device().type() == DeviceType::CUDA)
        {
            batchnorm2d_cuda_float32(input, scale, bias, running_mean, running_variance, output, options.epsilon);
            return;
        }
#endif
#if defined(KL_ENABLE_ROCM)
        if (input.device().type() == DeviceType::ROCM)
        {
            batchnorm2d_rocm_float32(input, scale, bias, running_mean, running_variance, output, options.epsilon);
            return;
        }
#endif
#if defined(KL_ENABLE_CPU)
        batchnorm2d_cpu_float32(input, scale, bias, running_mean, running_variance, output, options.epsilon);
#endif
    }

    void batchnorm2d_training(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        Tensor &running_mean, Tensor &running_variance, Tensor &saved_mean, Tensor &saved_inverse_std,
        Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options,
        [[maybe_unused]] bool update_running_statistics)
    {
        validate_input(input, "batchnorm2d_training");
        detail::validate_batchnorm2d_options(options);
        validate_samples(input.shape(), valid_samples);
        validate_activation(input, output);
        validate_channels(input, DType::Float32, {&scale, &bias, &running_mean, &running_variance});
        validate_channels(input, DType::Float64, {&saved_mean, &saved_inverse_std});
        if (&input == &output || &saved_mean == &saved_inverse_std || &running_mean == &running_variance ||
            &running_mean == &scale || &running_mean == &bias || &running_variance == &scale ||
            &running_variance == &bias)
        {
            throw std::invalid_argument("BatchNorm2d training requires separate input, output, and statistics buffers");
        }
#if defined(KL_ENABLE_CUDA)
        if (input.device().type() == DeviceType::CUDA)
        {
            batchnorm2d_training_cuda_float32(
                input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
                output, valid_samples, options, update_running_statistics);
            return;
        }
#endif
#if defined(KL_ENABLE_ROCM)
        if (input.device().type() == DeviceType::ROCM)
        {
            batchnorm2d_training_rocm_float32(
                input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
                output, valid_samples, options, update_running_statistics);
            return;
        }
#endif
#if defined(KL_ENABLE_CPU)
        batchnorm2d_training_cpu_float32(
            input, scale, bias, running_mean, running_variance, saved_mean, saved_inverse_std,
            output, valid_samples, options, update_running_statistics);
#endif
    }

    void backward_batchnorm2d(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        Tensor &grad_input, Tensor &grad_scale, Tensor &grad_bias, std::size_t valid_samples)
    {
        validate_input(input, "backward_batchnorm2d");
        validate_samples(input.shape(), valid_samples);
        validate_activation(input, grad_output);
        validate_activation(input, grad_input);
        validate_channels(input, DType::Float32, {&scale, &grad_scale, &grad_bias});
        validate_channels(input, DType::Float64, {&saved_mean, &saved_inverse_std});
        if (&grad_scale == &grad_bias || &grad_scale == &scale || &grad_bias == &scale)
        {
            throw std::invalid_argument("BatchNorm2d backward requires separate scale and channel gradient buffers");
        }
#if defined(KL_ENABLE_CUDA)
        if (input.device().type() == DeviceType::CUDA)
        {
            backward_batchnorm2d_cuda_float32(
                input, scale, grad_output, saved_mean, saved_inverse_std,
                grad_input, grad_scale, grad_bias, valid_samples);
            return;
        }
#endif
#if defined(KL_ENABLE_ROCM)
        if (input.device().type() == DeviceType::ROCM)
        {
            backward_batchnorm2d_rocm_float32(
                input, scale, grad_output, saved_mean, saved_inverse_std,
                grad_input, grad_scale, grad_bias, valid_samples);
            return;
        }
#endif
#if defined(KL_ENABLE_CPU)
        backward_batchnorm2d_cpu_float32(
            input, scale, grad_output, saved_mean, saved_inverse_std,
            grad_input, grad_scale, grad_bias, valid_samples);
#endif
    }

}
