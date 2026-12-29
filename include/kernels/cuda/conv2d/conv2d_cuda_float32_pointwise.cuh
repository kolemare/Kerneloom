#ifndef KL_CONV2D_CUDA_FLOAT32_POINTWISE_CUH
#define KL_CONV2D_CUDA_FLOAT32_POINTWISE_CUH

#include <cstdint>

namespace kl::detail
{
    struct PointwiseConv2dGeometry
    {
        std::uint32_t input_height;
        std::uint32_t input_width;
        std::uint32_t output_height;
        std::uint32_t output_width;
        std::uint32_t output_channels;
        std::uint32_t input_channels;
        std::uint32_t stride_height;
        std::uint32_t stride_width;
        std::uint32_t padding_height;
        std::uint32_t padding_width;
    };

    void launch_pointwise_conv2d(
        const float *input, const float *filters, const float *bias, float *result,
        PointwiseConv2dGeometry geometry, std::uint32_t batch);
}

#endif // KL_CONV2D_CUDA_FLOAT32_POINTWISE_CUH
