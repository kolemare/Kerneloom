#include <cnn/layers/batchnorm2d_layer.hpp>

#include <backend/backend.hpp>
#include <ops/batchnorm2d.hpp>

#include <stdexcept>

namespace kl
{
    namespace
    {
        Shape channel_shape(std::size_t channels, DType dtype, Device device, const BatchNorm2dOptions &options)
        {
            if (device.type() != DeviceType::CPU)
            {
                detail::throw_backend_unavailable(device.type(), "BatchNorm2dLayer");
            }
#if !defined(KL_ENABLE_CPU)
            detail::throw_backend_unavailable(DeviceType::CPU, "BatchNorm2dLayer");
#endif
            if (channels == 0 || dtype != DType::Float32)
            {
                throw std::invalid_argument("BatchNorm2dLayer requires a positive channel count and Float32");
            }
            detail::validate_batchnorm2d_options(options);
            return Shape{channels};
        }
    }

    BatchNorm2dLayer::BatchNorm2dLayer(std::size_t channels, DType dtype, Device device, BatchNorm2dOptions options)
        : channels_(channels),
          options_(options),
          scale_(channel_shape(channels, dtype, device, options), dtype, device),
          bias_({channels}, dtype, device),
          running_mean_({channels}, dtype, device),
          running_variance_({channels}, dtype, device)
    {
        Initializer::initialize(scale_, InitializerType::Ones);
        Initializer::initialize(bias_, InitializerType::Zeros);
        Initializer::initialize(running_mean_, InitializerType::Zeros);
        Initializer::initialize(running_variance_, InitializerType::Ones);
    }

    BatchNorm2dLayer::TrainingState::TrainingState(const Shape &channel_shape)
        : mean(channel_shape, DType::Float64),
          inverse_std(channel_shape, DType::Float64),
          grad_scale(channel_shape),
          grad_bias(channel_shape)
    {
    }

    void BatchNorm2dLayer::initializeWeights(const InitializerType &type)
    {
        // Fan-based initializers apply to convolution and linear weights.
        const auto scale_initializer = type == InitializerType::KaimingUniform || type == InitializerType::XavierUniform
            ? InitializerType::Ones
            : type;
        Initializer::initialize(scale_, scale_initializer);
    }

    void BatchNorm2dLayer::initializeBiases(const InitializerType &type)
    {
        Initializer::initialize(bias_, type);
    }

    void BatchNorm2dLayer::prepareTraining()
    {
        if (!training_)
        {
            training_.emplace(Shape{channels_});
        }
        last_input_ = nullptr;
        setMode(LayerMode::Training);
    }

    bool BatchNorm2dLayer::verify() const
    {
        const Shape expected{channels_};
        const auto valid = [&](const Tensor &tensor)
        {
            return tensor.shape() == expected && tensor.dtype() == DType::Float32 &&
                   tensor.device().type() == DeviceType::CPU && tensor.storage() == Storage::RowMajor;
        };
        return valid(scale_) && valid(bias_) && valid(running_mean_) && valid(running_variance_);
    }

    Shape BatchNorm2dLayer::output_shape(const Shape &input_shape) const
    {
        if (input_shape.rank() != 4 || input_shape[1] != channels_ || input_shape.numel() == 0)
        {
            throw std::invalid_argument("BatchNorm2dLayer expects a nonempty NCHW input with matching channels");
        }
        return input_shape;
    }

    Tensor &BatchNorm2dLayer::forward(Tensor &input, TensorPool &pool, const LayerForwardContext &context)
    {
        last_input_ = nullptr;
        if (mode() == LayerMode::Training && !training_)
        {
            throw std::runtime_error("BatchNorm2dLayer::forward requires prepareTraining in training mode");
        }

        Tensor &output = pool.request(output_shape(input.shape()), scale_.dtype(), scale_.device(), Layout::NCHW);
        if (mode() == LayerMode::Training)
        {
            const auto valid_samples = context.valid_sample_count.value_or(input.shape()[0]);
            batchnorm2d_training(
                input, scale_, bias_, running_mean_, running_variance_, training_->mean, training_->inverse_std,
                output, valid_samples, options_, context.update_running_statistics);
            last_input_ = &input;
            last_valid_samples_ = valid_samples;
        }
        else
        {
            batchnorm2d(input, scale_, bias_, running_mean_, running_variance_, output, options_);
        }
        return output;
    }

    Tensor &BatchNorm2dLayer::backward(Tensor &grad_output, TensorPool &pool)
    {
        if (mode() != LayerMode::Training || last_input_ == nullptr)
        {
            throw std::runtime_error("BatchNorm2dLayer::backward requires a training forward pass");
        }

        Tensor &grad_input = pool.request(last_input_->shape(), last_input_->dtype(), last_input_->device(),
                                          last_input_->layout(), last_input_->storage());
        backward_batchnorm2d(
            *last_input_, scale_, grad_output, training_->mean, training_->inverse_std,
            grad_input, training_->grad_scale, training_->grad_bias, last_valid_samples_);
        return grad_input;
    }

    void BatchNorm2dLayer::collectParameters(std::vector<Parameter> &parameters)
    {
        if (!training_)
        {
            throw std::runtime_error("BatchNorm2dLayer::collectParameters called before prepareTraining");
        }
        parameters.push_back({&scale_, &training_->grad_scale});
        parameters.push_back({&bias_, &training_->grad_bias});
    }

    Tensor &BatchNorm2dLayer::scale()
    {
        return scale_;
    }

    Tensor &BatchNorm2dLayer::bias()
    {
        return bias_;
    }

    Tensor &BatchNorm2dLayer::runningMean()
    {
        return running_mean_;
    }

    Tensor &BatchNorm2dLayer::runningVariance()
    {
        return running_variance_;
    }

}
