#ifndef KL_BATCHNORM2D_CUDA_FLOAT32_CUH
#define KL_BATCHNORM2D_CUDA_FLOAT32_CUH

#include <cnn/options/batchnorm2d_options.hpp>
#include <core/tensor.hpp>

#include <cstddef>

namespace kl
{

    void batchnorm2d_cuda_float32(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        const Tensor &running_mean, const Tensor &running_variance, Tensor &output, float epsilon);

    void batchnorm2d_training_cuda_float32(
        const Tensor &input, const Tensor &scale, const Tensor &bias,
        Tensor &running_mean, Tensor &running_variance, Tensor &saved_mean, Tensor &saved_inverse_std,
        Tensor &output, std::size_t valid_samples, const BatchNorm2dOptions &options, bool update_running_statistics);

    void backward_batchnorm2d_cuda_float32(
        const Tensor &input, const Tensor &scale, const Tensor &grad_output,
        const Tensor &saved_mean, const Tensor &saved_inverse_std,
        Tensor &grad_input, Tensor &grad_scale, Tensor &grad_bias, std::size_t valid_samples);

}

#endif // KL_BATCHNORM2D_CUDA_FLOAT32_CUH
