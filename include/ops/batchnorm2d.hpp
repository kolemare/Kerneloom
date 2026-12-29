#ifndef KL_BATCHNORM2D_HPP
#define KL_BATCHNORM2D_HPP

#include <cnn/options/batchnorm2d_options.hpp>
#include <core/tensor.hpp>

#include <cstddef>
#include <string_view>

namespace kl
{

    void batchnorm2d(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, Tensor &output,
        const BatchNorm2dOptions &options = {});

    // Saved statistics are Float64 channel vectors. Activations, affine parameters,
    // and running statistics are Float32. Only the first valid_samples contribute.
    void batchnorm2d_training(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        Tensor &running_mean, Tensor &running_variance, Tensor &saved_mean, Tensor &saved_inverse_std,
        Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options = {},
        bool update_running_statistics = true);

    void backward_batchnorm2d(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        Tensor &grad_input, Tensor &grad_scale, Tensor &grad_bias, std::size_t valid_samples);

    namespace detail
    {
        void validate_batchnorm2d_device(DeviceType device_type, std::string_view operation);
        void validate_batchnorm2d_options(const BatchNorm2dOptions &options);
    }

}

#endif // KL_BATCHNORM2D_HPP
