#ifndef KL_BATCHNORM2D_LAYER_HPP
#define KL_BATCHNORM2D_LAYER_HPP

#include <cnn/layers/layer.hpp>
#include <cnn/options/batchnorm2d_options.hpp>

#include <cstddef>
#include <optional>

namespace kl
{

    class BatchNorm2dLayer final : public Layer
    {
    public:
        BatchNorm2dLayer(std::size_t channels, DType dtype, Device device, BatchNorm2dOptions options = {});

        void initializeWeights(const InitializerType &type) override;
        void initializeBiases(const InitializerType &type) override;
        void prepareTraining() override;
        bool verify() const override;
        Shape output_shape(const Shape &input_shape) const override;
        Tensor &forward(Tensor &input, TensorPool &pool, const LayerForwardContext &context = {}) override;
        Tensor &backward(Tensor &grad_output, TensorPool &pool) override;
        void collectParameters(std::vector<Parameter> &parameters) override;

        Tensor &scale();
        Tensor &bias();
        Tensor &runningMean();
        Tensor &runningVariance();

    private:
        struct TrainingState
        {
            TrainingState(const Shape &channel_shape, Device device);

            Tensor mean;
            Tensor inverse_std;
            Tensor grad_scale;
            Tensor grad_bias;
        };

        std::size_t channels_;
        Device device_;
        BatchNorm2dOptions options_;
        Tensor scale_;
        Tensor bias_;
        Tensor running_mean_;
        Tensor running_variance_;
        std::optional<TrainingState> training_;
        const Tensor *last_input_ = nullptr;
        std::size_t last_valid_samples_ = 0;
    };

}

#endif // KL_BATCHNORM2D_LAYER_HPP
