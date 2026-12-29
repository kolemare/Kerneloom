#include <backend/backend.hpp>
#include <cnn/layers/spatial_output_size.hpp>
#include <cnn/network/initializer.hpp>
#include <core/copy.hpp>
#include <ops/activation.hpp>
#include <ops/avgpool2d.hpp>
#include <ops/conv2d.hpp>
#include <ops/linear.hpp>
#include <ops/maxpool2d.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace
{
    constexpr auto dtype = kl::DType::Float32;
    constexpr auto nchw = kl::Layout::NCHW;
    constexpr std::size_t input_size = 224;
    constexpr std::size_t classes = 1000;

    void add_on_host(kl::Tensor &output, const kl::Tensor &shortcut)
    {
        auto *values = static_cast<float *>(output.data());
        const auto *skip = static_cast<const float *>(shortcut.data());
        for (std::size_t i = 0; i < output.numel(); ++i)
        {
            values[i] += skip[i];
        }
    }

    void add_shortcut(kl::Tensor &output, const kl::Tensor &shortcut)
    {
        if (output.shape() != shortcut.shape())
        {
            throw std::runtime_error("ResNet-18 shortcut shape does not match the residual output");
        }

        const auto cpu = kl::Device::cpu();
        if (output.device().type() == kl::DeviceType::CPU)
        {
            add_on_host(output, shortcut);
            return;
        }

        // The manual example handles residual addition on the host for GPU inputs.
        auto host_output = output.to(cpu);
        const auto host_shortcut = shortcut.to(cpu);
        add_on_host(host_output, host_shortcut);
        kl::copy(output, host_output);
    }

    class Convolution
    {
    public:
        Convolution(std::size_t in_channels, std::size_t out_channels, std::size_t kernel,
                    std::size_t stride, std::size_t padding, kl::Device device, std::uint32_t seed)
            : weights_({out_channels, in_channels, kernel, kernel}, dtype, device),
              bias_({out_channels}, dtype, device),
              options_{.stride_h = stride, .stride_w = stride,
                       .padding_h = padding, .padding_w = padding, .use_bias = true}
        {
            // These synthetic parameters represent the inference convolution after BatchNorm folding.
            kl::Initializer::initialize(weights_, {.type = kl::InitializerType::KaimingUniform, .seed = seed});
            kl::Initializer::initialize(bias_, kl::InitializerType::Zeros);
        }

        kl::Tensor forward(const kl::Tensor &input) const
        {
            const auto &shape = input.shape();
            const auto &filter = weights_.shape();
            kl::Tensor output(
                {shape[0], filter[0],
                 kl::detail::spatial_output_size(shape[2], filter[2], options_.padding_h, options_.stride_h),
                 kl::detail::spatial_output_size(shape[3], filter[3], options_.padding_w, options_.stride_w)},
                dtype, input.device(), nchw);
            kl::conv2d(input, weights_, &bias_, output, options_);
            return output;
        }

    private:
        kl::Tensor weights_;
        kl::Tensor bias_;
        kl::Conv2dOptions options_;
    };

    class BasicBlock
    {
    public:
        BasicBlock(std::size_t in_channels, std::size_t out_channels, std::size_t stride,
                   kl::Device device, std::uint32_t &seed)
            : first_(in_channels, out_channels, 3, stride, 1, device, seed++),
              second_(out_channels, out_channels, 3, 1, 1, device, seed++)
        {
            if (stride != 1 || in_channels != out_channels)
            {
                projection_.emplace(in_channels, out_channels, 1, stride, 0, device, seed++);
            }
        }

        kl::Tensor forward(const kl::Tensor &input) const
        {
            auto hidden = first_.forward(input);
            kl::activation(hidden, kl::ActivationType::ReLU);
            auto output = second_.forward(hidden);
            if (projection_)
            {
                const auto shortcut = projection_->forward(input);
                add_shortcut(output, shortcut);
            }
            else
            {
                add_shortcut(output, input);
            }
            kl::activation(output, kl::ActivationType::ReLU);
            return output;
        }

    private:
        Convolution first_;
        Convolution second_;
        std::optional<Convolution> projection_;
    };

    class ResNet18
    {
    public:
        explicit ResNet18(kl::Device device)
            : stem_(3, 64, 7, 2, 3, device, 1),
              classifier_({classes, 512}, dtype, device),
              bias_({classes}, dtype, device)
        {
            std::uint32_t seed = 2;
            std::size_t in_channels = 64;
            blocks_.reserve(8);
            for (const auto channels : std::array<std::size_t, 4>{64, 128, 256, 512})
            {
                const std::size_t stride = channels == in_channels ? 1 : 2;
                blocks_.emplace_back(in_channels, channels, stride, device, seed);
                blocks_.emplace_back(channels, channels, 1, device, seed);
                in_channels = channels;
            }
            kl::Initializer::initialize(classifier_, {.type = kl::InitializerType::XavierUniform, .seed = seed});
            kl::Initializer::initialize(bias_, kl::InitializerType::Zeros);
        }

        kl::Tensor forward(const kl::Tensor &input) const
        {
            auto stem = stem_.forward(input);
            kl::activation(stem, kl::ActivationType::ReLU);
            const auto &stem_shape = stem.shape();
            constexpr kl::Pooling2dOptions max_pool{
                .kernel_h = 3, .kernel_w = 3, .stride_h = 2, .stride_w = 2, .padding_h = 1, .padding_w = 1};
            kl::Tensor features(
                {stem_shape[0], stem_shape[1],
                 kl::detail::spatial_output_size(stem_shape[2], max_pool.kernel_h, max_pool.padding_h, max_pool.stride_h),
                 kl::detail::spatial_output_size(stem_shape[3], max_pool.kernel_w, max_pool.padding_w, max_pool.stride_w)},
                dtype, input.device(), nchw);
            kl::maxpool2d(stem, features, max_pool);

            for (const auto &block : blocks_)
            {
                features = block.forward(features);
            }

            const auto &shape = features.shape();
            kl::Tensor pooled({shape[0], shape[1], 1, 1}, dtype, input.device(), nchw);
            kl::avgpool2d(features, pooled,
                          {.kernel_h = shape[2], .kernel_w = shape[3], .stride_h = 1, .stride_w = 1});
            pooled.reshape_inplace({shape[0], shape[1]});
            pooled.set_layout(kl::Layout::Unknown);

            kl::Tensor logits({shape[0], classes}, dtype, input.device());
            kl::linear(pooled, classifier_, &bias_, logits);
            return logits;
        }

    private:
        Convolution stem_;
        std::vector<BasicBlock> blocks_;
        kl::Tensor classifier_;
        kl::Tensor bias_;
    };
}

int main(int argc, char *argv[])
{
    try
    {
        const auto device = kl::device_from_command_line(argc, argv);
        kl::Tensor input({1, 3, input_size, input_size}, dtype, device, nchw);
        kl::Initializer::initialize(input, {.type = kl::InitializerType::XavierUniform, .seed = 1234});

        const ResNet18 model(device);
        const auto logits = model.forward(input).to(kl::Device::cpu());
        const auto *values = static_cast<const float *>(logits.data());
        if (!std::all_of(values, values + logits.numel(), [](float value) { return std::isfinite(value); }))
        {
            throw std::runtime_error("ResNet-18 produced non-finite logits");
        }

        std::cout << "ResNet-18 on " << kl::to_string(device.type()) << " produced "
                  << logits.numel() << " finite logits with synthetic input and weights\n"
                  << "Logit checksum = " << std::accumulate(values, values + logits.numel(), 0.0) << '\n';
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
