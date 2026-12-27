#ifndef KL_TEST_CUDNN_CONV2D_CUH
#define KL_TEST_CUDNN_CONV2D_CUH

#ifdef KL_ENABLE_CUDA

#include "suites/cuda/vendor/cudnn_descriptors.cuh"

#include <cnn/options/conv2d_options.hpp>
#include <core/tensor.hpp>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

namespace kl::test
{
    class CudnnConv2dForwardFloat32
    {
    public:
        CudnnConv2dForwardFloat32(
            const Tensor &input,
            const Tensor &filters,
            const Tensor *bias,
            Tensor &output,
            const Conv2dOptions &options,
            std::size_t workspace_limit)
            : input_(input),
              filters_(filters),
              bias_(options.use_bias ? bias : nullptr),
              output_(output),
              input_descriptor_(input),
              output_descriptor_(output)
        {
            const auto &filter_shape = filters.shape();
            check_cudnn(
                cudnnSetFilter4dDescriptor(
                    filter_descriptor_.get(), CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                    static_cast<int>(filter_shape[0]), static_cast<int>(filter_shape[1]),
                    static_cast<int>(filter_shape[2]), static_cast<int>(filter_shape[3])),
                "Failed to set cuDNN convolution filter descriptor");
            check_cudnn(
                cudnnSetConvolution2dDescriptor(
                    convolution_descriptor_.get(),
                    static_cast<int>(options.padding_h), static_cast<int>(options.padding_w),
                    static_cast<int>(options.stride_h), static_cast<int>(options.stride_w),
                    1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT),
                "Failed to set cuDNN convolution descriptor");
            check_cudnn(
                cudnnSetConvolutionMathType(convolution_descriptor_.get(), CUDNN_FMA_MATH),
                "Failed to set cuDNN FP32 convolution math type");

            int batch = 0;
            int channels = 0;
            int height = 0;
            int width = 0;
            check_cudnn(
                cudnnGetConvolution2dForwardOutputDim(
                    convolution_descriptor_.get(), input_descriptor_.get(), filter_descriptor_.get(),
                    &batch, &channels, &height, &width),
                "Failed to query cuDNN convolution output shape");
            const Shape expected_shape{
                static_cast<std::size_t>(batch), static_cast<std::size_t>(channels),
                static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
            if (output.shape() != expected_shape)
            {
                throw std::runtime_error("Conv2d output shape differs from cuDNN");
            }

            if (bias_ != nullptr)
            {
                bias_descriptor_ = makeVendorResource<cudnnTensorDescriptor_t, cudnnDestroyTensorDescriptor>(
                    cudnnCreateTensorDescriptor, check_cudnn, "Failed to create cuDNN convolution bias descriptor");
                check_cudnn(
                    cudnnSetTensor4dDescriptor(
                        bias_descriptor_.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, channels, 1, 1),
                    "Failed to set cuDNN convolution bias descriptor");
            }

            selectAlgorithm(workspace_limit);
        }

        void run()
        {
            constexpr float one = 1.0F;
            constexpr float zero = 0.0F;
            check_cudnn(
                cudnnConvolutionForward(
                    handle_.get(), &one, input_descriptor_.get(), input_.data(),
                    filter_descriptor_.get(), filters_.data(), convolution_descriptor_.get(), algorithm_,
                    workspace_ ? workspace_->data() : nullptr, workspace_ ? workspace_->nbytes() : 0,
                    &zero, output_descriptor_.get(), output_.data()),
                "cuDNN convolution forward failed");
            if (bias_ != nullptr)
            {
                check_cudnn(
                    cudnnAddTensor(
                        handle_.get(), &one, bias_descriptor_.get(), bias_->data(),
                        &one, output_descriptor_.get(), output_.data()),
                    "cuDNN convolution bias add failed");
            }
        }

    private:
        void selectAlgorithm(std::size_t workspace_limit)
        {
            int max_algorithms = 0;
            check_cudnn(
                cudnnGetConvolutionForwardAlgorithmMaxCount(handle_.get(), &max_algorithms),
                "Failed to query cuDNN convolution algorithm count");
            std::vector<cudnnConvolutionFwdAlgoPerf_t> algorithms(static_cast<std::size_t>(max_algorithms));
            int returned = 0;
            const auto status = cudnnGetConvolutionForwardAlgorithm_v7(
                handle_.get(), input_descriptor_.get(), filter_descriptor_.get(), convolution_descriptor_.get(),
                output_descriptor_.get(), max_algorithms, &returned, algorithms.data());
            if (status != CUDNN_STATUS_NOT_SUPPORTED)
            {
                check_cudnn(status, "Failed to query cuDNN convolution algorithms");
                for (int index = 0; index < returned; ++index)
                {
                    const auto &candidate = algorithms[index];
                    if (candidate.status == CUDNN_STATUS_SUCCESS &&
                        candidate.mathType == CUDNN_FMA_MATH && candidate.memory <= workspace_limit)
                    {
                        algorithm_ = candidate.algo;
                        if (candidate.memory != 0)
                        {
                            workspace_.emplace(Shape{candidate.memory}, DType::UInt8, output_.device());
                        }
                        return;
                    }
                }
            }

            // Directly query the implicit GEMM fallback with the same FP32 math mode.
            std::size_t workspace_bytes = 0;
            check_cudnn(
                cudnnGetConvolutionForwardWorkspaceSize(
                    handle_.get(), input_descriptor_.get(), filter_descriptor_.get(), convolution_descriptor_.get(),
                    output_descriptor_.get(), algorithm_, &workspace_bytes),
                "Failed to query workspace for cuDNN implicit GEMM");
            if (workspace_bytes > workspace_limit)
            {
                throw std::runtime_error("cuDNN convolution workspace exceeds the benchmark limit");
            }
            if (workspace_bytes != 0)
            {
                workspace_.emplace(Shape{workspace_bytes}, DType::UInt8, output_.device());
            }
        }

        const Tensor &input_;
        const Tensor &filters_;
        const Tensor *bias_;
        Tensor &output_;
        CudnnHandle handle_;
        CudnnTensorDescriptor input_descriptor_;
        CudnnTensorDescriptor output_descriptor_;
        VendorResource<cudnnFilterDescriptor_t, cudnnDestroyFilterDescriptor> filter_descriptor_ =
            makeVendorResource<cudnnFilterDescriptor_t, cudnnDestroyFilterDescriptor>(
                cudnnCreateFilterDescriptor, check_cudnn, "Failed to create cuDNN convolution filter descriptor");
        VendorResource<cudnnConvolutionDescriptor_t, cudnnDestroyConvolutionDescriptor> convolution_descriptor_ =
            makeVendorResource<cudnnConvolutionDescriptor_t, cudnnDestroyConvolutionDescriptor>(
                cudnnCreateConvolutionDescriptor, check_cudnn, "Failed to create cuDNN convolution descriptor");
        VendorResource<cudnnTensorDescriptor_t, cudnnDestroyTensorDescriptor> bias_descriptor_;
        cudnnConvolutionFwdAlgo_t algorithm_ = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
        std::optional<Tensor> workspace_;
    };
}

#endif // KL_ENABLE_CUDA

#endif // KL_TEST_CUDNN_CONV2D_CUH
