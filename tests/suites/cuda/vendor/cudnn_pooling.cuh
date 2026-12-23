#ifndef KL_TEST_CUDNN_POOLING_HPP
#define KL_TEST_CUDNN_POOLING_HPP

#ifdef KL_ENABLE_CUDA

#include "common/pooling_shape.hpp"
#include "suites/cuda/vendor/cudnn_descriptors.cuh"

namespace kl::test
{

    inline void cudnnPool2dForwardFloat32(
        CudnnHandle &handle,
        const CudnnTensorDescriptor &input_descriptor,
        const CudnnTensorDescriptor &output_descriptor,
        const CudnnPoolingDescriptor &pooling_descriptor,
        const Tensor &input,
        Tensor &output)
    {
        constexpr float alpha = 1.0F;
        constexpr float beta = 0.0F;
        check_cudnn(
            cudnnPoolingForward(
                handle.get(), pooling_descriptor.get(), &alpha,
                input_descriptor.get(), input.data(), &beta,
                output_descriptor.get(), output.data()),
            "cuDNN pooling forward failed");
    }

    inline Tensor cudnnPool2dForwardFloat32(
        const Tensor &input,
        cudnnPoolingMode_t mode,
        std::size_t kernel_height,
        std::size_t kernel_width,
        std::size_t padding_height,
        std::size_t padding_width,
        std::size_t stride_height,
        std::size_t stride_width)
    {
        Tensor output(
            pooling2dOutputShape(input.shape(), kernel_height, kernel_width,
                padding_height, padding_width, stride_height, stride_width),
            DType::Float32, Device::cuda());

        CudnnHandle handle;
        const CudnnTensorDescriptor input_descriptor(input);
        const CudnnTensorDescriptor output_descriptor(output);
        const CudnnPoolingDescriptor pooling_descriptor(
            mode, kernel_height, kernel_width, padding_height, padding_width, stride_height, stride_width);
        cudnnPool2dForwardFloat32(handle, input_descriptor, output_descriptor, pooling_descriptor, input, output);
        return output;
    }

}

#endif // KL_ENABLE_CUDA

#endif // KL_TEST_CUDNN_POOLING_HPP
