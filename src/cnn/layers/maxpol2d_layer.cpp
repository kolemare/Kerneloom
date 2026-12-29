#include <cnn/layers/maxpool2d_layer.hpp>
#include <cnn/layers/spatial_output_size.hpp>

#include <core/layout.hpp>
#include <core/storage.hpp>

#include <ops/backward_maxpool2d.hpp>
#include <ops/maxpool2d.hpp>
#include <ops/maxpool2d_with_indices.hpp>

#include <stdexcept>

namespace kl
{

    MaxPool2dLayer::MaxPool2dLayer(Pooling2dOptions options)
        : options_(options)
    {
    }

    void MaxPool2dLayer::initializeBiases(const InitializerType &type)
    {
        (void)type;
    }

    void MaxPool2dLayer::initializeWeights(const InitializerType &type)
    {
        (void)type;
    }

    void MaxPool2dLayer::prepareTraining()
    {
        mode_ = LayerMode::Training;
    }

    bool MaxPool2dLayer::verify() const
    {
        if (options_.kernel_h == 0 || options_.kernel_w == 0)
        {
            return false;
        }

        if (options_.stride_h == 0 || options_.stride_w == 0)
        {
            return false;
        }

        return true;
    }

    Shape MaxPool2dLayer::output_shape(
        const Shape &input_shape) const
    {
        if (input_shape.rank() != 4)
        {
            throw std::runtime_error("MaxPool2dLayer expects input shape N x C x H x W");
        }

        const std::size_t output_height = detail::spatial_output_size(
            input_shape[2],
            options_.kernel_h,
            options_.padding_h,
            options_.stride_h);

        const std::size_t output_width = detail::spatial_output_size(
            input_shape[3],
            options_.kernel_w,
            options_.padding_w,
            options_.stride_w);

        return Shape{
            input_shape[0],
            input_shape[1],
            output_height,
            output_width};
    }

    Tensor &MaxPool2dLayer::forward(
        Tensor &input,
        TensorPool &pool,
        const LayerForwardContext &)
    {
        has_last_input_shape_ = false;
        const bool cache_hit = cache_key_.matches(input);
        if (!cache_hit)
        {
            cache_key_.reset();
            cached_output_shape_ = output_shape(input.shape());
        }

        Tensor &result = pool.request(
            cached_output_shape_,
            input.dtype(),
            input.device(),
            Layout::NCHW,
            Storage::RowMajor);

        const bool training = mode() == LayerMode::Training;
        if (training)
        {
            prepare_indices(cached_output_shape_, input.device());
            maxpool2d_with_indices(input, result, *indices_, options_);
        }
        else
        {
            maxpool2d(input, result, options_);
        }

        if (!cache_hit)
        {
            cache_key_.capture(input);
        }

        if (training)
        {
            last_input_shape_ = cache_key_.shape();
            has_last_input_shape_ = true;
        }

        return result;
    }

    Tensor &MaxPool2dLayer::backward(
        Tensor &grad_output,
        TensorPool &pool)
    {
        if (mode() != LayerMode::Training)
        {
            throw std::runtime_error("MaxPool2dLayer::backward called while layer is not in training mode");
        }

        if (!has_last_input_shape_ || indices_ == nullptr)
        {
            throw std::runtime_error("MaxPool2dLayer::backward requires a training forward pass");
        }

        if (grad_output.shape() != cached_output_shape_)
        {
            throw std::runtime_error("MaxPool2dLayer::backward gradient shape must match the forward output");
        }

        Tensor &grad_input = pool.request(
            last_input_shape_,
            cache_key_.dtype(),
            Device(cache_key_.device_type()),
            Layout::NCHW,
            Storage::RowMajor);

        backward_maxpool2d(*indices_, grad_output, grad_input);

        return grad_input;
    }

    Tensor &MaxPool2dLayer::indices()
    {
        if (indices_ == nullptr)
        {
            throw std::runtime_error("MaxPool2dLayer::indices called before training forward");
        }

        return *indices_;
    }

    bool MaxPool2dLayer::hasIndices() const
    {
        return indices_ != nullptr;
    }

    const Pooling2dOptions &MaxPool2dLayer::options() const
    {
        return options_;
    }

    void MaxPool2dLayer::prepare_indices(
        const Shape &shape,
        Device device)
    {
        if (indices_ != nullptr &&
            indices_->shape() == shape &&
            indices_->device().type() == device.type())
        {
            return;
        }

        indices_ = std::make_unique<Tensor>(
            shape,
            DType::Int32,
            device,
            Layout::NCHW,
            Storage::RowMajor);
    }

}
