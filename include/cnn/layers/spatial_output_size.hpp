#ifndef KL_SPATIAL_OUTPUT_SIZE_HPP
#define KL_SPATIAL_OUTPUT_SIZE_HPP

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace kl::detail
{
    inline std::size_t spatial_output_size(
        std::size_t input_size,
        std::size_t kernel_size,
        std::size_t padding,
        std::size_t stride)
    {
        if (kernel_size == 0 || stride == 0)
        {
            throw std::runtime_error("Spatial kernel size and stride must be greater than zero");
        }

        if (padding > (std::numeric_limits<std::size_t>::max() - input_size) / 2)
        {
            throw std::runtime_error("Spatial padding exceeds the maximum padded input size");
        }

        const std::size_t padded_input_size = input_size + 2 * padding;
        if (kernel_size > padded_input_size)
        {
            throw std::runtime_error("Spatial kernel cannot be larger than the padded input");
        }

        return (padded_input_size - kernel_size) / stride + 1;
    }
}

#endif // KL_SPATIAL_OUTPUT_SIZE_HPP
