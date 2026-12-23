#ifndef KL_TEST_POOLING_SHAPE_HPP
#define KL_TEST_POOLING_SHAPE_HPP

#include <core/shape.hpp>

#include <cstddef>

namespace kl::test
{

    inline Shape pooling2dOutputShape(
        const Shape &input,
        std::size_t kernel_height,
        std::size_t kernel_width,
        std::size_t padding_height,
        std::size_t padding_width,
        std::size_t stride_height,
        std::size_t stride_width)
    {
        return {input[0], input[1],
                (input[2] + 2 * padding_height - kernel_height) / stride_height + 1,
                (input[3] + 2 * padding_width - kernel_width) / stride_width + 1};
    }

}

#endif // KL_TEST_POOLING_SHAPE_HPP
