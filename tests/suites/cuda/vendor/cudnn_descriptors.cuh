#ifndef KL_TEST_CUDNN_DESCRIPTORS_HPP
#define KL_TEST_CUDNN_DESCRIPTORS_HPP

#ifdef KL_ENABLE_CUDA

#include "suites/cuda/vendor/cudnn_handle.cuh"

#include <core/tensor.hpp>

#include <cstddef>
#include <stdexcept>

namespace kl::test
{

    class CudnnTensorDescriptor
    {
    public:
        explicit CudnnTensorDescriptor(const Tensor &tensor)
        {
            const auto &shape = tensor.shape();
            if (shape.rank() != 4)
            {
                throw std::runtime_error("cuDNN tensor descriptor expects rank-4 tensor");
            }
            if (tensor.dtype() != DType::Float32)
            {
                throw std::runtime_error("cuDNN tensor descriptor expects Float32 tensor");
            }

            descriptor_ = makeVendorResource<cudnnTensorDescriptor_t, cudnnDestroyTensorDescriptor>(
                cudnnCreateTensorDescriptor, check_cudnn, "Failed to create cuDNN tensor descriptor");
            check_cudnn(
                cudnnSetTensor4dDescriptor(
                    descriptor_.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                    static_cast<int>(shape[0]), static_cast<int>(shape[1]),
                    static_cast<int>(shape[2]), static_cast<int>(shape[3])),
                "Failed to set cuDNN tensor descriptor");
        }

        CudnnTensorDescriptor(const CudnnTensorDescriptor &) = delete;
        CudnnTensorDescriptor &operator=(const CudnnTensorDescriptor &) = delete;

        [[nodiscard]] cudnnTensorDescriptor_t get() const
        {
            return descriptor_.get();
        }

    private:
        VendorResource<cudnnTensorDescriptor_t, cudnnDestroyTensorDescriptor> descriptor_;
    };

    class CudnnPoolingDescriptor
    {
    public:
        CudnnPoolingDescriptor(
            cudnnPoolingMode_t mode,
            std::size_t kernel_height,
            std::size_t kernel_width,
            std::size_t padding_height,
            std::size_t padding_width,
            std::size_t stride_height,
            std::size_t stride_width)
            : descriptor_(makeVendorResource<cudnnPoolingDescriptor_t, cudnnDestroyPoolingDescriptor>(
                  cudnnCreatePoolingDescriptor, check_cudnn, "Failed to create cuDNN pooling descriptor"))
        {
            check_cudnn(
                cudnnSetPooling2dDescriptor(
                    descriptor_.get(), mode, CUDNN_PROPAGATE_NAN,
                    static_cast<int>(kernel_height), static_cast<int>(kernel_width),
                    static_cast<int>(padding_height), static_cast<int>(padding_width),
                    static_cast<int>(stride_height), static_cast<int>(stride_width)),
                "Failed to set cuDNN pooling descriptor");
        }

        CudnnPoolingDescriptor(const CudnnPoolingDescriptor &) = delete;
        CudnnPoolingDescriptor &operator=(const CudnnPoolingDescriptor &) = delete;

        [[nodiscard]] cudnnPoolingDescriptor_t get() const
        {
            return descriptor_.get();
        }

    private:
        VendorResource<cudnnPoolingDescriptor_t, cudnnDestroyPoolingDescriptor> descriptor_;
    };

}

#endif // KL_ENABLE_CUDA

#endif // KL_TEST_CUDNN_DESCRIPTORS_HPP
