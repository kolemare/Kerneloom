#ifndef KL_TEST_ONEDNN_HPP
#define KL_TEST_ONEDNN_HPP

#include <cnn/options/pooling2d_options.hpp>
#include <ops/activation.hpp>

#include <functional>
#include <string>

namespace kl::test
{
    std::function<void()> makeOneDnnActivationForward(ActivationType type, Tensor &tensor);

    std::function<void()> makeOneDnnActivationBackward(
        ActivationType type, const Tensor &activation_output, const Tensor &grad_output, Tensor &grad_input);

    std::function<void()> makeOneDnnLinearForward(
        const Tensor &input, const Tensor &weights, const Tensor *bias, Tensor &output);

    std::function<void()> makeOneDnnLinearGradInput(
        const Tensor &weights, const Tensor &grad_output, Tensor &grad_input);

    std::function<void()> makeOneDnnLinearGradWeights(
        const Tensor &input, const Tensor &grad_output, Tensor &grad_weights);

    std::function<void()> makeOneDnnLinearGradBias(const Tensor &grad_output, Tensor &grad_bias);

    enum class PoolingKind
    {
        Average,
        Max
    };

    std::function<void()> makeOneDnnPoolingForward(
        const Tensor &input, Tensor &output, const Pooling2dOptions &options, PoolingKind kind);

    const std::string &oneDnnBenchmarkName();
}

#endif // KL_TEST_ONEDNN_HPP
