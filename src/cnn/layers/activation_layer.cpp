#include <cnn/layers/activation_layer.hpp>

#include <core/copy.hpp>

#include <ops/activation.hpp>
#include <ops/backward_activation.hpp>
#include <ops/validation/activation_validation.hpp>

#include <stdexcept>

namespace kl
{

    ActivationLayer::ActivationLayer(ActivationType activation_type)
        : activation_type_(activation_type)
    {
    }

    void ActivationLayer::initializeBiases(const InitializerType &type)
    {
        (void)type;
    }

    void ActivationLayer::initializeWeights(const InitializerType &type)
    {
        (void)type;
    }

    void ActivationLayer::prepareTraining()
    {
        mode_ = LayerMode::Training;
    }

    bool ActivationLayer::verify() const
    {
        switch (activation_type_)
        {
        case ActivationType::ReLU:
        case ActivationType::Sigmoid:
        case ActivationType::Tanh:
            return true;

        default:
            return false;
        }
    }

    Shape ActivationLayer::output_shape(
        const Shape &input_shape) const
    {
        return input_shape;
    }

    Tensor &ActivationLayer::forward(
        Tensor &input,
        TensorPool &pool,
        const LayerForwardContext &)
    {
        saved_output_ = nullptr;
        validate_activation_tensor(input, activation_type_);

        Tensor *snapshot = nullptr;
        if (mode() == LayerMode::Training)
        {
            snapshot = &pool.request(
                input.shape(),
                input.dtype(),
                input.device(),
                input.layout(),
                input.storage());
        }

        activation_unchecked(input, activation_type_);

        if (snapshot != nullptr)
        {
            copy(*snapshot, input);
            saved_output_ = snapshot;
        }

        return input;
    }

    Tensor &ActivationLayer::backward(
        Tensor &grad_output,
        TensorPool &pool)
    {
        (void)pool;

        if (saved_output_ == nullptr || mode() != LayerMode::Training)
        {
            throw std::runtime_error("ActivationLayer::backward requires a training forward pass");
        }

        backward_activation(*saved_output_, grad_output, activation_type_);
        return grad_output;
    }

    ActivationType ActivationLayer::activation_type() const
    {
        return activation_type_;
    }

}
