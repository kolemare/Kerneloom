#ifndef KL_TEST_CONV2D_FORWARD_OPTIONS_HPP
#define KL_TEST_CONV2D_FORWARD_OPTIONS_HPP

#include <array>
#include <cstddef>

namespace kl::test::options::conv2d_forward
{
    struct Spatial
    {
        std::size_t height;
        std::size_t width;
    };

    struct Shape
    {
        const char *name;
        std::size_t batch_size;
        std::size_t input_channels;
        std::size_t output_channels;
        Spatial input;
        Spatial filter;
        Spatial stride{1, 1};
        Spatial padding{0, 0};
    };

    enum class BenchmarkBias
    {
        Without,
        With,
        Both
    };

    struct BenchmarkCase
    {
        Shape shape;
        BenchmarkBias bias;

        constexpr bool supportsBias(bool with_bias) const
        {
            return bias == BenchmarkBias::Both ||
                   bias == (with_bias ? BenchmarkBias::With : BenchmarkBias::Without);
        }
    };

    // N, input channels, output channels, then (height, width) pairs.
    // Every validation shape runs with and without bias.
    inline constexpr std::array validation_shapes{
        Shape{"Single Element", 1, 1, 1, {1, 1}, {1, 1}},
        Shape{"Single Input Channel", 1, 1, 7, {6, 9}, {3, 3}},
        Shape{"Single Output Channel", 2, 5, 1, {7, 9}, {3, 3}},
        Shape{"Single Row", 2, 3, 5, {1, 13}, {1, 5}, {1, 2}, {0, 2}},
        Shape{"Single Column", 2, 3, 5, {13, 1}, {5, 1}, {2, 1}, {2, 0}},
        Shape{"Filter Covers Input", 2, 3, 5, {4, 7}, {4, 7}},
        Shape{"Single Output Row", 1, 3, 5, {4, 13}, {4, 3}},
        Shape{"Single Output Column", 1, 3, 5, {13, 4}, {3, 4}},

        // Filter orientation, padding, and output-size flooring matter here.
        Shape{"Horizontal Rectangular Filter", 2, 5, 7, {11, 19}, {3, 7}},
        Shape{"Vertical Rectangular Filter", 2, 5, 7, {19, 11}, {7, 3}},
        Shape{"Even Padded Filter", 3, 3, 9, {11, 15}, {2, 4}, {2, 2}, {1, 2}},
        Shape{"Height Padding Only", 1, 4, 7, {11, 15}, {3, 5}, {1, 1}, {2, 0}},
        Shape{"Width Padding Only", 1, 4, 7, {15, 11}, {5, 3}, {1, 1}, {0, 2}},
        Shape{"Filter Exceeds Unpadded Input", 1, 3, 5, {2, 3}, {4, 5}, {1, 1}, {1, 1}},
        Shape{"Padding Only Windows", 2, 3, 5, {1, 2}, {1, 1}, {1, 1}, {3, 2}},
        Shape{"Stride Samples Only Padding", 1, 2, 3, {1, 1}, {1, 1}, {2, 2}, {1, 1}},
        Shape{"Exact Stride Division", 2, 3, 7, {15, 19}, {3, 4}, {2, 3}},
        Shape{"Stride With Height And Width Remainders", 2, 3, 7, {16, 20}, {3, 4}, {2, 3}},
        Shape{"Unequal Strides And Padding", 3, 5, 9, {14, 23}, {3, 5}, {2, 3}, {2, 1}},
        Shape{"Stride Larger Than Filter", 2, 3, 5, {14, 23}, {2, 3}, {4, 6}},
        Shape{"Stride Leaves One Window", 2, 3, 5, {5, 7}, {3, 3}, {8, 9}},
        Shape{"Stride 2 Pointwise On Odd Input", 2, 5, 7, {15, 17}, {1, 1}, {2, 2}},

        // Change the output height and width across tile boundaries independently.
        Shape{"Output Height Below 16", 2, 3, 7, {15, 16}, {1, 1}},
        Shape{"Output At 16 By 16", 2, 3, 7, {16, 16}, {1, 1}},
        Shape{"Output Height Above 16", 2, 3, 7, {17, 16}, {1, 1}},
        Shape{"Output Width Below 16", 2, 3, 7, {16, 15}, {1, 1}},
        Shape{"Output Width Above 16", 2, 3, 7, {16, 17}, {1, 1}},
        Shape{"Output At 32 By 32", 2, 3, 7, {32, 32}, {3, 3}, {1, 1}, {1, 1}},
        Shape{"Output Tails On Both Axes", 3, 17, 33, {31, 33}, {3, 3}, {1, 1}, {1, 1}},
        Shape{"Very Wide Output", 2, 3, 5, {3, 1025}, {1, 7}, {1, 1}, {0, 3}},
        Shape{"Very Tall Output", 2, 3, 5, {1025, 3}, {7, 1}, {1, 1}, {3, 0}},

        // Vary channel reuse and output-plane indexing with small comparison buffers.
        Shape{"Aligned Channels", 4, 32, 64, {15, 17}, {3, 3}, {1, 1}, {1, 1}},
        Shape{"Input Channel Tail", 4, 33, 64, {15, 17}, {3, 3}, {1, 1}, {1, 1}},
        Shape{"Output Channel Tail", 4, 32, 65, {15, 17}, {3, 3}, {1, 1}, {1, 1}},
        Shape{"Deep Pointwise Reduction", 2, 2049, 7, {3, 5}, {1, 1}},
        Shape{"Large Filter", 2, 7, 9, {23, 31}, {11, 9}, {2, 1}, {5, 4}},
        Shape{"65535 Output Planes", 255, 1, 257, {1, 1}, {1, 1}},
        Shape{"65536 Output Planes", 256, 1, 256, {1, 1}, {1, 1}},

        // Representative CNN layers.
        Shape{"CNN 32x32 Valid Convolution", 8, 3, 32, {32, 32}, {3, 3}},
        Shape{"ResNet 7x7 Stem", 1, 3, 64, {224, 224}, {7, 7}, {2, 2}, {3, 3}},
        Shape{"ResNet 3x3 Block", 1, 64, 64, {56, 56}, {3, 3}, {1, 1}, {1, 1}},
        Shape{"ResNet 3x3 Downsample With Spatial Tails", 2, 128, 128, {29, 33}, {3, 3}, {2, 2}, {1, 1}},
        Shape{"ResNet 1x1 Expansion", 1, 64, 256, {56, 56}, {1, 1}},
        Shape{"Batched Strided Pointwise With Channel Tails", 3, 65, 67, {13, 13}, {1, 1}, {2, 2}},
    };

    inline constexpr std::array benchmark_shapes{
        BenchmarkCase{{"Tiny Launch Overhead", 1, 1, 1, {3, 3}, {3, 3}}, BenchmarkBias::Both},
        BenchmarkCase{{"Small Padded 3x3", 1, 8, 16, {16, 16}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Both},
        BenchmarkCase{{"CNN 32x32 Valid Convolution Batch 64", 64, 3, 32, {32, 32}, {3, 3}}, BenchmarkBias::Both},
        BenchmarkCase{{"CNN Second Convolution Batch 64", 64, 32, 64, {15, 15}, {3, 3}}, BenchmarkBias::Without},
        BenchmarkCase{{"CNN Third Convolution Batch 64", 64, 64, 64, {6, 6}, {3, 3}}, BenchmarkBias::Without},

        // ResNet inference and training shapes.
        BenchmarkCase{{"ResNet 7x7 Stem Batch 1", 1, 3, 64, {224, 224}, {7, 7}, {2, 2}, {3, 3}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 7x7 Stem Batch 32", 32, 3, 64, {224, 224}, {7, 7}, {2, 2}, {3, 3}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 7x7 Stem Batch 64", 64, 3, 64, {224, 224}, {7, 7}, {2, 2}, {3, 3}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 7x7 Stem Batch 128", 128, 3, 64, {224, 224}, {7, 7}, {2, 2}, {3, 3}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 7x7 Stem Batch 256", 256, 3, 64, {224, 224}, {7, 7}, {2, 2}, {3, 3}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 7x7 Stem Batch 512", 512, 3, 64, {224, 224}, {7, 7}, {2, 2}, {3, 3}}, BenchmarkBias::Without},

        BenchmarkCase{{"ResNet 3x3 Block Batch 1", 1, 64, 64, {56, 56}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Block Batch 32", 32, 64, 64, {56, 56}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Block Batch 64", 64, 64, 64, {56, 56}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Block Batch 128", 128, 64, 64, {56, 56}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Block Batch 256", 256, 64, 64, {56, 56}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Block Batch 512", 512, 64, 64, {56, 56}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Without},

        BenchmarkCase{{"ResNet 3x3 Downsample Batch 1", 1, 128, 128, {56, 56}, {3, 3}, {2, 2}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Downsample", 8, 128, 128, {56, 56}, {3, 3}, {2, 2}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Downsample Batch 32", 32, 128, 128, {56, 56}, {3, 3}, {2, 2}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Downsample Batch 64", 64, 128, 128, {56, 56}, {3, 3}, {2, 2}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Downsample Batch 128", 128, 128, 128, {56, 56}, {3, 3}, {2, 2}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Downsample Batch 256", 256, 128, 128, {56, 56}, {3, 3}, {2, 2}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 3x3 Downsample Batch 512", 512, 128, 128, {56, 56}, {3, 3}, {2, 2}, {1, 1}}, BenchmarkBias::Without},

        BenchmarkCase{{"ResNet 1x1 Expansion Batch 1", 1, 64, 256, {56, 56}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Expansion", 8, 64, 256, {56, 56}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Expansion Batch 32", 32, 64, 256, {56, 56}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Expansion Batch 64", 64, 64, 256, {56, 56}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Expansion Batch 128", 128, 64, 256, {56, 56}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Expansion Batch 256", 256, 64, 256, {56, 56}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Expansion Batch 512", 512, 64, 256, {56, 56}, {1, 1}}, BenchmarkBias::Without},

        BenchmarkCase{{"ResNet 1x1 Shortcut Projection Batch 1", 1, 1024, 2048, {14, 14}, {1, 1}, {2, 2}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Shortcut Projection", 8, 1024, 2048, {14, 14}, {1, 1}, {2, 2}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Shortcut Projection Batch 32", 32, 1024, 2048, {14, 14}, {1, 1}, {2, 2}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Shortcut Projection Batch 64", 64, 1024, 2048, {14, 14}, {1, 1}, {2, 2}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Shortcut Projection Batch 128", 128, 1024, 2048, {14, 14}, {1, 1}, {2, 2}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Shortcut Projection Batch 256", 256, 1024, 2048, {14, 14}, {1, 1}, {2, 2}}, BenchmarkBias::Without},
        BenchmarkCase{{"ResNet 1x1 Shortcut Projection Batch 512", 512, 1024, 2048, {14, 14}, {1, 1}, {2, 2}}, BenchmarkBias::Without},

        // Stress the spatial, channel, batch, and filter dimensions without comparing large outputs.
        BenchmarkCase{{"Strided Rectangular Convolution", 4, 33, 65, {97, 257}, {3, 7}, {2, 3}, {1, 3}}, BenchmarkBias::Both},
        BenchmarkCase{{"High Channel Count Pointwise", 8, 1024, 1024, {14, 14}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"Large Spatial 3x3", 1, 32, 64, {512, 512}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"Large Odd 3x3", 9, 65, 97, {113, 109}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::Both},
        BenchmarkCase{{"Large Receptive Field", 2, 16, 32, {128, 128}, {11, 11}, {1, 2}, {5, 5}}, BenchmarkBias::Without},
        BenchmarkCase{{"Large Batch Pointwise", 512, 64, 96, {14, 14}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"Large Spatial Output Pointwise", 4, 8, 16, {1025, 1001}, {1, 1}}, BenchmarkBias::With},
    };

    inline constexpr std::array vram_stress_shapes{
        BenchmarkCase{{"Large Spatial Pointwise Stress", 64, 24, 24, {512, 512}, {1, 1}}, BenchmarkBias::Without},
        BenchmarkCase{{"Odd Padded 3x3 Stress", 64, 15, 29, {641, 449}, {3, 3}, {1, 1}, {1, 1}}, BenchmarkBias::With},
        BenchmarkCase{{"Strided Rectangular Stress", 64, 19, 43, {641, 577}, {3, 1}, {2, 1}, {1, 0}}, BenchmarkBias::Without},
        BenchmarkCase{{"Large Batch Pointwise Stress", 128, 20, 18, {512, 512}, {1, 1}}, BenchmarkBias::With},
    };

    inline constexpr double float32_absolute_tolerance = 1.0e-3;
    inline constexpr double float32_relative_tolerance = 1.0e-3;
    inline constexpr std::size_t vendor_workspace_limit = 256 * 1024 * 1024;
    inline constexpr std::size_t warmup_iterations = 3;
    inline constexpr std::size_t measured_iterations = 5;
}

#endif // KL_TEST_CONV2D_FORWARD_OPTIONS_HPP
