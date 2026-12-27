#ifndef KL_TEST_LINEAR_FORWARD_OPTIONS_HPP
#define KL_TEST_LINEAR_FORWARD_OPTIONS_HPP

#include <array>
#include <cstddef>

namespace kl::test::options::linear_forward
{

    struct Shape
    {
        const char *name;
        std::size_t batch_size;
        std::size_t input_features;
        std::size_t output_features;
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
        std::size_t cpu_batch_size = shape.batch_size;

        constexpr bool supportsBias(bool with_bias) const
        {
            return bias == BenchmarkBias::Both ||
                   bias == (with_bias ? BenchmarkBias::With : BenchmarkBias::Without);
        }

        constexpr Shape forCpuBenchmark() const
        {
            return {shape.name, cpu_batch_size, shape.input_features, shape.output_features};
        }
    };

    // Dimensions are batch size (M), input features (K), and output features (N).
    // Every validation shape runs with and without bias.
    inline constexpr std::array validation_shapes{
        Shape{"Single Element", 1, 1, 1},
        Shape{"Single Batch Small", 1, 7, 5},
        Shape{"Single Input Feature", 8, 1, 13},
        Shape{"Single Output Feature", 8, 13, 1},
        Shape{"Single Long Dot Product", 1, 65537, 1},
        Shape{"Small Odd", 7, 13, 11},

        // One element below, at, and above the tile boundaries.
        Shape{"Below 16", 15, 15, 15},
        Shape{"At 16", 16, 16, 16},
        Shape{"Above 16", 17, 17, 17},
        Shape{"Below 32", 31, 31, 31},
        Shape{"At 32", 32, 32, 32},
        Shape{"Above 32", 33, 33, 33},
        Shape{"Below 64", 63, 63, 63},
        Shape{"At 64", 64, 64, 64},
        Shape{"Above 64", 65, 65, 65},
        Shape{"Below 128", 127, 127, 127},
        Shape{"At 128", 128, 128, 128},
        Shape{"Above 128", 129, 129, 129},

        // Rectangular and long-axis cases keep the output comparison bounded.
        Shape{"Medium Odd", 33, 257, 129},
        Shape{"Wide Small", 16, 1024, 17},
        Shape{"Tall Small", 1024, 17, 16},
        Shape{"Very Tall Odd Batch", 65537, 7, 17},
        Shape{"Very Wide Odd Output", 7, 17, 65537},
        Shape{"Batch One Large Features", 1, 4096, 4096},
        Shape{"Small Output Deep Reduction", 256, 4096, 256},
        Shape{"Small Output Very Deep Reduction", 256, 16384, 256},

        // Exercise the GPU dispatch thresholds and the independent M, N, and K tails.
        Shape{"One Block Below Large Grid", 64, 32, 8128},
        Shape{"Large Aligned Output", 512, 128, 1024},
        Shape{"Large Output With Odd Edges", 511, 65, 1025},
        Shape{"ROCm Wide Grid Threshold", 1024, 64, 1921},
        Shape{"Wide Tile Odd Edges", 1025, 33, 1921},
        Shape{"Wide Tile Batch Tail", 1025, 64, 2048},
        Shape{"Wide Tile Output Tail", 1024, 64, 2049},
        Shape{"Wide Tile Reduction Tail", 1024, 65, 2048},
        Shape{"Wide Tile Outer Product", 1025, 1, 1921},
        Shape{"Wide Tile Deep Aligned Reduction", 1024, 8192, 2048},

        // ResNet ImageNet classifiers.
        Shape{"ResNet-18/34 Classifier Batch 1", 1, 512, 1000},
        Shape{"ResNet-18/34 Classifier Batch 32", 32, 512, 1000},
        Shape{"ResNet-18/34 Classifier Batch 64", 64, 512, 1000},
        Shape{"ResNet-18/34 Classifier Batch 128", 128, 512, 1000},
        Shape{"ResNet-18/34 Classifier Batch 256", 256, 512, 1000},
        Shape{"ResNet-18/34 Classifier Batch 512", 512, 512, 1000},
        Shape{"ResNet-50/101/152 Classifier Batch 1", 1, 2048, 1000},
        Shape{"ResNet-50/101/152 Classifier Batch 32", 32, 2048, 1000},
        Shape{"ResNet-50/101/152 Classifier Batch 64", 64, 2048, 1000},
        Shape{"ResNet-50/101/152 Classifier Batch 128", 128, 2048, 1000},
        Shape{"ResNet-50/101/152 Classifier Batch 256", 256, 2048, 1000},
        Shape{"ResNet-50/101/152 Classifier Batch 512", 512, 2048, 1000},
    };

    // Timing-only workloads. The optional last value caps M on CPU.
    inline constexpr std::array benchmark_shapes{
        BenchmarkCase{{"Tiny Launch Overhead", 1, 128, 128}, BenchmarkBias::Without},
        BenchmarkCase{{"Batch One Wide Projection", 1, 1024, 16384}, BenchmarkBias::Without},
        BenchmarkCase{{"Small Realistic MLP", 32, 512, 512}, BenchmarkBias::Both},
        BenchmarkCase{{"Small Unaligned MLP", 63, 513, 257}, BenchmarkBias::Both},
        BenchmarkCase{{"Batch 64 Training Hidden", 64, 256, 128}, BenchmarkBias::With},
        BenchmarkCase{{"Batch 64 Training Classifier", 64, 128, 10}, BenchmarkBias::With},
        BenchmarkCase{{"Medium Realistic MLP", 128, 1024, 1024}, BenchmarkBias::Without},
        BenchmarkCase{{"Large Output With Odd Edges", 511, 65, 1025}, BenchmarkBias::Both},
        BenchmarkCase{{"Transformer Projection", 256, 768, 3072}, BenchmarkBias::Both},
        BenchmarkCase{{"Transformer Feed Forward", 128, 4096, 11008}, BenchmarkBias::Without},
        BenchmarkCase{{"Tall Batch Moderate Features", 2048, 512, 512}, BenchmarkBias::Without},
        BenchmarkCase{{"Skinny Input Wide Output", 1024, 128, 4096}, BenchmarkBias::Without},
        BenchmarkCase{{"Wide Input Skinny Output", 1024, 4096, 128}, BenchmarkBias::Without},
        BenchmarkCase{{"Deep Reduction With Small Output", 256, 32768, 256}, BenchmarkBias::Without, 64},
        BenchmarkCase{{"Very Tall Skinny Output", 65536, 1024, 128}, BenchmarkBias::Without, 8192},
        BenchmarkCase{{"Very Wide Short Reduction", 8192, 128, 16384}, BenchmarkBias::Without, 1024},
        BenchmarkCase{{"Large Square", 4096, 4096, 4096}, BenchmarkBias::Without},
        BenchmarkCase{{"Large Odd Square", 4097, 4095, 4099}, BenchmarkBias::Without, 1024},
        BenchmarkCase{{"Wide Tile Deep Aligned Reduction", 1024, 8192, 2048}, BenchmarkBias::Both, 128},
        BenchmarkCase{{"Large Aligned Deep Reduction", 4096, 16384, 8192}, BenchmarkBias::Without, 256},
        BenchmarkCase{{"Large Non-Square", 5632, 22528, 11264}, BenchmarkBias::Without, 768},
        BenchmarkCase{{"Demanding Odd Shape", 5633, 22527, 11265}, BenchmarkBias::Without, 769},
        BenchmarkCase{{"Bias Tall Batch", 4096, 512, 4096}, BenchmarkBias::With},
        BenchmarkCase{{"Bias Add Large", 28672, 512, 32768}, BenchmarkBias::With, 8192},
        BenchmarkCase{{"Bias Add Odd", 28673, 513, 32769}, BenchmarkBias::With, 8193},

        // ResNet ImageNet classifiers.
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 1", 1, 512, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 32", 32, 512, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 64", 64, 512, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 128", 128, 512, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 256", 256, 512, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 512", 512, 512, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 1", 1, 2048, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 32", 32, 2048, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 64", 64, 2048, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 128", 128, 2048, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 256", 256, 2048, 1000}, BenchmarkBias::With},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 512", 512, 2048, 1000}, BenchmarkBias::With},
    };

    inline constexpr double float32_absolute_tolerance =
        1.0e-3;

    inline constexpr double float32_relative_tolerance =
        1.0e-3;

    inline constexpr std::size_t warmup_iterations =
        3;

    inline constexpr std::size_t measured_iterations =
        10;

}

#endif // KL_TEST_LINEAR_FORWARD_OPTIONS_HPP
