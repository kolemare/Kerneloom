#include <data/image_transform.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace kl
{

    namespace
    {

        static_assert(std::numeric_limits<float>::is_iec559 &&
                      std::numeric_limits<float>::digits == 24);

        float normalized_pixel(std::uint8_t pixel)
        {
            return static_cast<float>(pixel) / 255.0f;
        }

        std::uint16_t round_to_nearest_even(std::uint32_t bits, unsigned discarded_bits)
        {
            const auto halfway = std::uint32_t{1} << (discarded_bits - 1);
            const auto retained_lsb = (bits >> discarded_bits) & 1u;
            return static_cast<std::uint16_t>((bits + (halfway - 1) + retained_lsb) >> discarded_bits);
        }

        std::uint16_t float16_pixel(std::uint8_t pixel)
        {
            if (pixel == 0)
            {
                return 0;
            }

            // Every nonzero normalized byte is in the normal binary16 range.
            const auto bits = std::bit_cast<std::uint32_t>(normalized_pixel(pixel));
            constexpr auto exponent_bias_difference = (127u - 15u) << 23;
            return round_to_nearest_even(bits - exponent_bias_difference, 13);
        }

        std::uint16_t bfloat16_pixel(std::uint8_t pixel)
        {
            const auto bits = std::bit_cast<std::uint32_t>(normalized_pixel(pixel));
            return round_to_nearest_even(bits, 16);
        }

        template <typename T, typename ConvertPixel>
        void write_pixels_chw(
            const Image &image,
            void *destination,
            std::size_t output_width,
            std::size_t output_height,
            ConvertPixel convert_pixel)
        {
            const std::uint8_t *source =
                image.data();
            auto *output = static_cast<T *>(destination);

            const std::size_t plane_size =
                output_width *
                output_height;

            for (std::size_t y = 0;
                 y < output_height;
                 ++y)
            {
                const std::size_t source_y =
                    y *
                    image.height() /
                    output_height;

                for (std::size_t x = 0;
                     x < output_width;
                     ++x)
                {
                    const std::size_t source_x =
                        x *
                        image.width() /
                        output_width;

                    const std::size_t source_index =
                        (source_y *
                             image.width() +
                         source_x) *
                        image.channels();

                    const std::size_t output_index =
                        y *
                            output_width +
                        x;

                    for (std::size_t channel = 0;
                         channel < 3;
                         ++channel)
                    {
                        output[channel * plane_size + output_index] =
                            convert_pixel(source[source_index + channel]);
                    }
                }
            }
        }

    }

    ImageTransform::ImageTransform(
        std::size_t output_width,
        std::size_t output_height)
        : output_width_(output_width),
          output_height_(output_height)
    {
        if (output_width_ == 0 ||
            output_height_ == 0)
        {
            throw std::runtime_error(
                "ImageTransform output dimensions must be greater than zero");
        }
    }

    void ImageTransform::write_chw(
        const Image &image,
        void *destination,
        DType dtype) const
    {
        if (destination == nullptr)
        {
            throw std::runtime_error(
                "ImageTransform received null destination");
        }

        if (image.channels() != 3)
        {
            throw std::runtime_error(
                "ImageTransform currently expects RGB images");
        }

        const auto raw_pixel = [](std::uint8_t pixel) { return pixel; };

        switch (dtype)
        {
        case DType::Float32:
            write_pixels_chw<float>(image, destination, output_width_, output_height_, normalized_pixel);
            return;

        case DType::Float64:
            write_pixels_chw<double>(image, destination, output_width_, output_height_, normalized_pixel);
            return;

        case DType::Float16:
            write_pixels_chw<std::uint16_t>(image, destination, output_width_, output_height_, float16_pixel);
            return;

        case DType::BFloat16:
            write_pixels_chw<std::uint16_t>(image, destination, output_width_, output_height_, bfloat16_pixel);
            return;

        case DType::Int32:
            write_pixels_chw<std::int32_t>(image, destination, output_width_, output_height_, raw_pixel);
            return;

        case DType::Int8:
            write_pixels_chw<std::int8_t>(
                image, destination, output_width_, output_height_,
                [](std::uint8_t pixel) { return static_cast<std::int8_t>(static_cast<int>(pixel) - 128); });
            return;

        case DType::UInt8:
            write_pixels_chw<std::uint8_t>(image, destination, output_width_, output_height_, raw_pixel);
            return;

        default:
            throw std::runtime_error(
                "ImageTransform received an unknown dtype");
        }
    }

    std::size_t ImageTransform::output_width() const
    {
        return output_width_;
    }

    std::size_t ImageTransform::output_height() const
    {
        return output_height_;
    }

    std::size_t ImageTransform::output_channels() const
    {
        return 3;
    }

    std::size_t ImageTransform::output_numel() const
    {
        return output_channels() *
               output_width_ *
               output_height_;
    }

}
