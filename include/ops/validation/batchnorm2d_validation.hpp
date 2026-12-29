#ifndef KL_BATCHNORM2D_VALIDATION_HPP
#define KL_BATCHNORM2D_VALIDATION_HPP

#include <cnn/options/batchnorm2d_options.hpp>
#include <core/tensor.hpp>

#include <cstddef>
#include <string_view>

namespace kl
{

    void validate_batchnorm2d_inputs(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, const Tensor &output,
        const BatchNorm2dOptions &options);

    void validate_batchnorm2d_training_inputs(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        const Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options);

    void validate_backward_batchnorm2d_inputs(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        const Tensor &grad_input, const Tensor &grad_scale, const Tensor &grad_bias,
        std::size_t valid_samples);

    namespace detail
    {
        void validate_batchnorm2d_device(DeviceType device_type, std::string_view operation);
        void validate_batchnorm2d_options(const BatchNorm2dOptions &options);
    }

}

#endif // KL_BATCHNORM2D_VALIDATION_HPP
