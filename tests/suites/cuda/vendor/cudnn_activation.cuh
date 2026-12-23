#ifndef KL_TEST_CUDNN_ACTIVATION_HPP
#define KL_TEST_CUDNN_ACTIVATION_HPP

#ifdef KL_ENABLE_CUDA

#include "suites/cuda/vendor/cudnn_descriptors.cuh"

#include <core/tensor.hpp>

#include <cudnn.h>

namespace kl::test
{

    class CudnnActivationDescriptor
    {
    public:
        explicit CudnnActivationDescriptor(cudnnActivationMode_t mode)
            : descriptor_(makeVendorResource<cudnnActivationDescriptor_t, cudnnDestroyActivationDescriptor>(
                  cudnnCreateActivationDescriptor, check_cudnn, "Failed to create cuDNN activation descriptor"))
        {
            check_cudnn(
                cudnnSetActivationDescriptor(descriptor_.get(), mode, CUDNN_PROPAGATE_NAN, 0.0),
                "Failed to set cuDNN activation descriptor");
        }

        CudnnActivationDescriptor(const CudnnActivationDescriptor &) = delete;
        CudnnActivationDescriptor &operator=(const CudnnActivationDescriptor &) = delete;

        [[nodiscard]] cudnnActivationDescriptor_t get() const
        {
            return descriptor_.get();
        }

    private:
        VendorResource<cudnnActivationDescriptor_t, cudnnDestroyActivationDescriptor> descriptor_;
    };

    inline void cudnnActivationForwardFloat32(
        CudnnHandle &handle,
        const CudnnTensorDescriptor &input_descriptor,
        const CudnnTensorDescriptor &output_descriptor,
        const CudnnActivationDescriptor &activation_descriptor,
        const Tensor &input,
        Tensor &output)
    {
        const float alpha =
            1.0F;

        const float beta =
            0.0F;

        check_cudnn(
            cudnnActivationForward(
                handle.get(),
                activation_descriptor.get(),
                &alpha,
                input_descriptor.get(),
                input.data(),
                &beta,
                output_descriptor.get(),
                output.data()),
            "cuDNN activation forward failed");
    }

    inline void cudnnActivationForwardFloat32(
        CudnnHandle &handle,
        const CudnnTensorDescriptor &tensor_descriptor,
        const CudnnActivationDescriptor &activation_descriptor,
        const Tensor &input,
        Tensor &output)
    {
        cudnnActivationForwardFloat32(
            handle,
            tensor_descriptor,
            tensor_descriptor,
            activation_descriptor,
            input,
            output);
    }

    inline Tensor cudnnActivationForwardFloat32(
        const Tensor &input,
        cudnnActivationMode_t mode)
    {
        Tensor output(
            input.shape(),
            input.dtype(),
            input.device());

        CudnnHandle handle;

        CudnnTensorDescriptor input_descriptor(
            input);

        CudnnTensorDescriptor output_descriptor(
            output);

        CudnnActivationDescriptor activation_descriptor(
            mode);

        cudnnActivationForwardFloat32(
            handle,
            input_descriptor,
            output_descriptor,
            activation_descriptor,
            input,
            output);

        return output;
    }

    inline void cudnnSoftmaxForwardFloat32(
        CudnnHandle &handle,
        const CudnnTensorDescriptor &input_descriptor,
        const CudnnTensorDescriptor &output_descriptor,
        const Tensor &input,
        Tensor &output)
    {
        const float alpha =
            1.0F;

        const float beta =
            0.0F;

        check_cudnn(
            cudnnSoftmaxForward(
                handle.get(),
                CUDNN_SOFTMAX_ACCURATE,
                CUDNN_SOFTMAX_MODE_CHANNEL,
                &alpha,
                input_descriptor.get(),
                input.data(),
                &beta,
                output_descriptor.get(),
                output.data()),
            "cuDNN softmax forward failed");
    }

    inline void cudnnSoftmaxForwardFloat32(
        CudnnHandle &handle,
        const CudnnTensorDescriptor &tensor_descriptor,
        const Tensor &input,
        Tensor &output)
    {
        cudnnSoftmaxForwardFloat32(
            handle,
            tensor_descriptor,
            tensor_descriptor,
            input,
            output);
    }

    inline Tensor cudnnSoftmaxForwardFloat32(
        const Tensor &input)
    {
        Tensor output(
            input.shape(),
            input.dtype(),
            input.device());

        CudnnHandle handle;

        CudnnTensorDescriptor input_descriptor(
            input);

        CudnnTensorDescriptor output_descriptor(
            output);

        cudnnSoftmaxForwardFloat32(
            handle,
            input_descriptor,
            output_descriptor,
            input,
            output);

        return output;
    }

}

#endif // KL_ENABLE_CUDA

#endif // KL_TEST_CUDNN_ACTIVATION_HPP