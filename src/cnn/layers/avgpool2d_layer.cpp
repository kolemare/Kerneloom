#include <cnn/layers/avgpool2d_layer.hpp>
#include <cnn/layers/spatial_output_size.hpp>

#include <core/layout.hpp>
#include <core/storage.hpp>

#include <ops/avgpool2d.hpp>
#include <ops/backward_avgpool2d.hpp>

#include <stdexcept>

namespace kl
{

    AvgPool2dLayer::AvgPool2dLayer(Pooling2dOptions options)
        : options_(options)
    {
    }

    void AvgPool2dLayer::initializeBiases(const InitializerType &type)
    {
        (void)type;
    }

    void AvgPool2dLayer::initializeWeights(const InitializerType &type)
    {
        (void)type;
    }

    void AvgPool2dLayer::prepareTraining()
    {
        mode_ = LayerMode::Training;
    }

    bool AvgPool2dLayer::verify() const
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

    Shape AvgPool2dLayer::output_shape(
        const Shape &input_shape) const
    {
        if (input_shape.rank() != 4)
        {
            throw std::runtime_error("AvgPool2dLayer expects input shape N x C x H x W");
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

    Tensor &AvgPool2dLayer::forward(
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

        avgpool2d(input, result, options_);
        if (!cache_hit)
        {
            cache_key_.capture(input);
        }

        last_input_shape_ =
            cache_key_.shape();

        has_last_input_shape_ =
            true;

        return result;
    }

    Tensor &AvgPool2dLayer::backward(
        Tensor &grad_output,
        TensorPool &pool)
    {
        if (!has_last_input_shape_)
        {
            throw std::runtime_error("AvgPool2dLayer::backward called before forward");
        }

        if (mode() != LayerMode::Training)
        {
            throw std::runtime_error("AvgPool2dLayer::backward called while layer is not in training mode");
        }

        Tensor &grad_input = pool.request(
            last_input_shape_,
            cache_key_.dtype(),
            Device(cache_key_.device_type()),
            Layout::NCHW,
            Storage::RowMajor);

        backward_avgpool2d(grad_output, grad_input, options_);

        return grad_input;
    }

    const Pooling2dOptions &AvgPool2dLayer::options() const
    {
        return options_;
    }

}
