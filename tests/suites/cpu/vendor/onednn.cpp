#include "suites/cpu/vendor/onednn.hpp"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace kl::test
{
    namespace
    {
        using dnnl::algorithm;
        using dnnl::memory;
        using dnnl::prop_kind;
        using Arguments = std::unordered_map<int, memory>;

        const dnnl::engine &engine()
        {
            static const dnnl::engine cpu(dnnl::engine::kind::cpu, 0);
            return cpu;
        }

        memory::desc descriptor(const Tensor &tensor, memory::format_tag format)
        {
            const auto &dims = tensor.shape().dims();
            return {memory::dims(dims.begin(), dims.end()), memory::data_type::f32, format};
        }

        memory bind(const memory::desc &desc, const Tensor &tensor)
        {
            return {desc, engine(), const_cast<void *>(tensor.data())};
        }

        auto execution(dnnl::primitive primitive, Arguments arguments)
        {
            return [primitive = std::move(primitive), arguments = std::move(arguments),
                    stream = dnnl::stream(engine())]() mutable
            {
                primitive.execute(stream, arguments);
                stream.wait();
            };
        }

        struct ElementwiseAlgorithms
        {
            algorithm forward;
            algorithm backward;
        };

        ElementwiseAlgorithms elementwiseAlgorithms(ActivationType type)
        {
            switch (type)
            {
            case ActivationType::ReLU:
                return {algorithm::eltwise_relu, algorithm::eltwise_relu_use_dst_for_bwd};
            case ActivationType::Sigmoid:
                return {algorithm::eltwise_logistic, algorithm::eltwise_logistic_use_dst_for_bwd};
            case ActivationType::Tanh:
                return {algorithm::eltwise_tanh, algorithm::eltwise_tanh_use_dst_for_bwd};
            case ActivationType::Softmax:
                break;
            }
            throw std::invalid_argument("Expected an elementwise activation");
        }

        dnnl::inner_product_forward::primitive_desc linearForwardDescriptor(
            prop_kind mode, const memory::desc &input, const memory::desc &weights,
            const Tensor *bias, const memory::desc &output)
        {
            if (bias)
            {
                return {engine(), mode, input, weights, descriptor(*bias, memory::format_tag::a), output};
            }
            return {engine(), mode, input, weights, output};
        }
    }

    std::function<void()> makeOneDnnActivationForward(ActivationType type, Tensor &tensor)
    {
        if (type == ActivationType::Softmax)
        {
            const auto desc = descriptor(tensor, memory::format_tag::nchw);
            const auto data = bind(desc, tensor);
            const dnnl::softmax_forward::primitive_desc forward(
                engine(), prop_kind::forward_inference, algorithm::softmax_accurate, desc, desc, 1);
            return execution(dnnl::softmax_forward(forward), {{DNNL_ARG_SRC, data}, {DNNL_ARG_DST, data}});
        }

        const auto desc = descriptor(tensor, memory::format_tag::nchw);
        const auto data = bind(desc, tensor);
        const dnnl::eltwise_forward::primitive_desc forward(
            engine(), prop_kind::forward_inference, elementwiseAlgorithms(type).forward, desc, desc);
        return execution(dnnl::eltwise_forward(forward), {{DNNL_ARG_SRC, data}, {DNNL_ARG_DST, data}});
    }

    std::function<void()> makeOneDnnActivationBackward(
        ActivationType type, const Tensor &activation_output, const Tensor &grad_output, Tensor &grad_input)
    {
        const auto desc = descriptor(activation_output, memory::format_tag::nchw);
        const Arguments args{
            {DNNL_ARG_DST, bind(desc, activation_output)},
            {DNNL_ARG_DIFF_DST, bind(desc, grad_output)},
            {DNNL_ARG_DIFF_SRC, bind(desc, grad_input)}};
        if (type == ActivationType::Softmax)
        {
            const dnnl::softmax_forward::primitive_desc forward(
                engine(), prop_kind::forward_training, algorithm::softmax_accurate, desc, desc, 1);
            const dnnl::softmax_backward::primitive_desc backward(
                engine(), algorithm::softmax_accurate, desc, desc, desc, 1, forward);
            return execution(dnnl::softmax_backward(backward), args);
        }

        const auto algorithms = elementwiseAlgorithms(type);
        const dnnl::eltwise_forward::primitive_desc forward(
            engine(), prop_kind::forward_training, algorithms.forward, desc, desc);
        const dnnl::eltwise_backward::primitive_desc backward(
            engine(), algorithms.backward, desc, desc, desc, forward);
        return execution(dnnl::eltwise_backward(backward), args);
    }

    std::function<void()> makeOneDnnLinearForward(
        const Tensor &input, const Tensor &weights, const Tensor *bias, Tensor &output)
    {
        const auto input_desc = descriptor(input, memory::format_tag::ab);
        const auto weights_desc = descriptor(weights, memory::format_tag::ab);
        const auto output_desc = descriptor(output, memory::format_tag::ab);
        const auto forward = linearForwardDescriptor(
            prop_kind::forward_inference, input_desc, weights_desc, bias, output_desc);
        Arguments args{
            {DNNL_ARG_SRC, bind(input_desc, input)},
            {DNNL_ARG_WEIGHTS, bind(weights_desc, weights)},
            {DNNL_ARG_DST, bind(output_desc, output)}};
        if (bias)
        {
            args.emplace(DNNL_ARG_BIAS, bind(forward.bias_desc(), *bias));
        }
        return execution(dnnl::inner_product_forward(forward), std::move(args));
    }

    std::function<void()> makeOneDnnLinearGradInput(
        const Tensor &weights, const Tensor &grad_output, Tensor &grad_input)
    {
        const auto grad_output_desc = descriptor(grad_output, memory::format_tag::ab);
        const auto weights_desc = descriptor(weights, memory::format_tag::ab);
        const auto grad_input_desc = descriptor(grad_input, memory::format_tag::ab);
        const dnnl::matmul::primitive_desc matmul(engine(), grad_output_desc, weights_desc, grad_input_desc);
        return execution(dnnl::matmul(matmul), {
            {DNNL_ARG_SRC, bind(grad_output_desc, grad_output)},
            {DNNL_ARG_WEIGHTS, bind(weights_desc, weights)},
            {DNNL_ARG_DST, bind(grad_input_desc, grad_input)}});
    }

    std::function<void()> makeOneDnnLinearGradWeights(
        const Tensor &input, const Tensor &grad_output, Tensor &grad_weights)
    {
        const memory::desc grad_output_transposed(
            {static_cast<dnnl_dim_t>(grad_output.shape()[1]), static_cast<dnnl_dim_t>(grad_output.shape()[0])},
            memory::data_type::f32, memory::format_tag::ba);
        const auto input_desc = descriptor(input, memory::format_tag::ab);
        const auto grad_weights_desc = descriptor(grad_weights, memory::format_tag::ab);
        const dnnl::matmul::primitive_desc matmul(engine(), grad_output_transposed, input_desc, grad_weights_desc);
        return execution(dnnl::matmul(matmul), {
            {DNNL_ARG_SRC, bind(grad_output_transposed, grad_output)},
            {DNNL_ARG_WEIGHTS, bind(input_desc, input)},
            {DNNL_ARG_DST, bind(grad_weights_desc, grad_weights)}});
    }

    std::function<void()> makeOneDnnLinearGradBias(const Tensor &grad_output, Tensor &grad_bias)
    {
        const auto grad_output_desc = descriptor(grad_output, memory::format_tag::ab);
        const memory::desc ones_desc({1, static_cast<dnnl_dim_t>(grad_output.shape()[0])},
            memory::data_type::f32, memory::format_tag::ab);
        const memory::desc grad_bias_desc({1, static_cast<dnnl_dim_t>(grad_bias.shape()[0])},
            memory::data_type::f32, memory::format_tag::ab);
        const memory ones(ones_desc, engine());
        std::fill_n(static_cast<float *>(ones.get_data_handle()), grad_output.shape()[0], 1.0f);

        const dnnl::matmul::primitive_desc matmul(engine(), ones_desc, grad_output_desc, grad_bias_desc);
        return execution(dnnl::matmul(matmul), {
            {DNNL_ARG_SRC, ones},
            {DNNL_ARG_WEIGHTS, bind(grad_output_desc, grad_output)},
            {DNNL_ARG_DST, bind(grad_bias_desc, grad_bias)}});
    }

    std::function<void()> makeOneDnnPoolingForward(
        const Tensor &input, Tensor &output, const Pooling2dOptions &options, PoolingKind kind)
    {
        const auto input_desc = descriptor(input, memory::format_tag::nchw);
        const auto output_desc = descriptor(output, memory::format_tag::nchw);
        const memory::dims strides{static_cast<dnnl_dim_t>(options.stride_h), static_cast<dnnl_dim_t>(options.stride_w)};
        const memory::dims kernel{static_cast<dnnl_dim_t>(options.kernel_h), static_cast<dnnl_dim_t>(options.kernel_w)};
        const memory::dims padding{static_cast<dnnl_dim_t>(options.padding_h), static_cast<dnnl_dim_t>(options.padding_w)};
        const auto pooling_algorithm = kind == PoolingKind::Average ? algorithm::pooling_avg_exclude_padding : algorithm::pooling_max;
        const dnnl::pooling_forward::primitive_desc forward(
            engine(), prop_kind::forward_inference, pooling_algorithm, input_desc, output_desc,
            strides, kernel, {0, 0}, padding, padding);
        return execution(dnnl::pooling_forward(forward), {
            {DNNL_ARG_SRC, bind(input_desc, input)},
            {DNNL_ARG_DST, bind(output_desc, output)}});
    }

    const std::string &oneDnnBenchmarkName()
    {
        static const std::string name = []
        {
            const auto *version = dnnl::version();
            return "oneDNN " + std::to_string(version->major) + '.' +
                   std::to_string(version->minor) + '.' + std::to_string(version->patch);
        }();
        return name;
    }
}
