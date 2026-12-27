#ifndef KL_TEST_LINEAR_BACKWARD_OPTIONS_HPP
#define KL_TEST_LINEAR_BACKWARD_OPTIONS_HPP

#include <array>
#include <cstddef>

namespace kl::test::options::linear_backward
{

    struct Shape
    {
        const char *name;
        std::size_t batch_size;
        std::size_t input_features;
        std::size_t output_features;
    };

    enum class BenchmarkGradients
    {
        InputAndWeights,
        Bias,
        All
    };

    struct BenchmarkCase
    {
        Shape shape;
        BenchmarkGradients gradients;
        std::size_t cpu_batch_size = shape.batch_size;

        constexpr bool includesInputAndWeights() const
        {
            return gradients != BenchmarkGradients::Bias;
        }

        constexpr bool includesBias() const
        {
            return gradients != BenchmarkGradients::InputAndWeights;
        }

        constexpr Shape forCpuBenchmark() const
        {
            return {shape.name, cpu_batch_size, shape.input_features, shape.output_features};
        }
    };

    // Dimensions are batch size (M), input features (K), and output features (N).
    // Every validation shape checks input, weight, and bias gradients.
    inline constexpr std::array validation_shapes{
        Shape{"Single Element", 1, 1, 1},
        Shape{"Single Batch Small", 1, 7, 5},
        Shape{"Single Input Feature", 8, 1, 13},
        Shape{"Single Output Feature", 8, 13, 1},
        Shape{"Single Long Batch Reduction", 65537, 1, 1},
        Shape{"Single Long Output Reduction", 1, 1, 65537},
        Shape{"Small Odd", 7, 13, 11},

        // One element below, at, and above the tile boundaries.
        Shape{"Below 8", 7, 7, 7},
        Shape{"At 8", 8, 8, 8},
        Shape{"Above 8", 9, 9, 9},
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

        // Rectangular shapes and long axes keep the result comparisons bounded.
        Shape{"Medium Odd", 33, 257, 129},
        Shape{"Wide Small", 16, 1024, 17},
        Shape{"Tall Small", 1024, 17, 16},
        Shape{"Wide Output Small", 16, 17, 1024},
        Shape{"Very Tall Odd Batch", 65537, 7, 17},
        Shape{"Very Wide Odd Input", 7, 65537, 17},
        Shape{"Very Wide Odd Output", 7, 17, 65537},
        Shape{"Batch One Large Features", 1, 4096, 4096},
        Shape{"Aligned Deep Batch Reduction", 4096, 64, 64},
        Shape{"Aligned Deep Output Reduction", 64, 64, 4096},
        Shape{"Aligned Very Deep Batch Reduction", 16384, 256, 256},
        Shape{"Aligned Very Deep Output Reduction", 256, 256, 16384},
        Shape{"Large Aligned Output", 512, 128, 1024},
        Shape{"Large Output With Odd Edges", 511, 65, 1025},

        // Exercise the batch, input-feature, and output-feature tails independently.
        Shape{"Batch Tail", 257, 64, 128},
        Shape{"Input Feature Tail", 256, 65, 128},
        Shape{"Output Feature Tail", 256, 64, 129},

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
        BenchmarkCase{{"Tiny Launch Overhead", 1, 128, 128}, BenchmarkGradients::All},
        BenchmarkCase{{"Batch One Wide Projection", 1, 1024, 16384}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Small Realistic MLP", 32, 512, 512}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Small Unaligned MLP", 63, 513, 257}, BenchmarkGradients::All},
        BenchmarkCase{{"Batch 64 Training Hidden", 64, 256, 128}, BenchmarkGradients::All},
        BenchmarkCase{{"Batch 64 Training Classifier", 64, 128, 10}, BenchmarkGradients::All},
        BenchmarkCase{{"Medium Realistic MLP", 128, 1024, 1024}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Large Output With Odd Edges", 511, 65, 1025}, BenchmarkGradients::All},
        BenchmarkCase{{"Transformer Projection", 256, 768, 3072}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Transformer Feed Forward", 128, 4096, 11008}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Tall Batch Moderate Features", 2048, 512, 512}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Skinny Input Wide Output", 1024, 128, 4096}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Wide Input Skinny Output", 1024, 4096, 128}, BenchmarkGradients::InputAndWeights},
        BenchmarkCase{{"Deep Batch Reduction", 32768, 256, 256}, BenchmarkGradients::All, 512},
        BenchmarkCase{{"Deep Output Reduction", 256, 256, 32768}, BenchmarkGradients::InputAndWeights, 64},
        BenchmarkCase{{"Large Square", 4096, 4096, 4096}, BenchmarkGradients::InputAndWeights, 512},
        BenchmarkCase{{"Large Odd Square", 4097, 4095, 4099}, BenchmarkGradients::InputAndWeights, 513},
        BenchmarkCase{{"Large Non-Square", 8192, 17408, 8704}, BenchmarkGradients::InputAndWeights, 192},
        BenchmarkCase{{"Demanding Odd Shape", 8193, 17407, 8705}, BenchmarkGradients::InputAndWeights, 193},

        // Bias reductions use only M and N.
        BenchmarkCase{{"Bias Small Realistic", 32, 1, 512}, BenchmarkGradients::Bias},
        BenchmarkCase{{"Bias Transformer Projection", 256, 1, 3072}, BenchmarkGradients::Bias},
        BenchmarkCase{{"Bias Tall Batch", 4096, 1, 4096}, BenchmarkGradients::Bias},
        BenchmarkCase{{"Bias Add Large", 28672, 1, 65536}, BenchmarkGradients::Bias, 2048},
        BenchmarkCase{{"Bias Add Odd", 28673, 1, 65537}, BenchmarkGradients::Bias, 2049},

        // ResNet ImageNet classifiers.
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 1", 1, 512, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 32", 32, 512, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 64", 64, 512, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 128", 128, 512, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 256", 256, 512, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-18/34 Classifier Batch 512", 512, 512, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 1", 1, 2048, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 32", 32, 2048, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 64", 64, 2048, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 128", 128, 2048, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 256", 256, 2048, 1000}, BenchmarkGradients::All},
        BenchmarkCase{{"ResNet-50/101/152 Classifier Batch 512", 512, 2048, 1000}, BenchmarkGradients::All},
    };

    inline constexpr double float32_absolute_tolerance =
        1.0e-3;

    inline constexpr double float32_relative_tolerance =
        1.0e-3;

    inline constexpr std::size_t warmup_iterations =
        3;

    inline constexpr std::size_t measured_iterations =
        5;

}

#endif // KL_TEST_LINEAR_BACKWARD_OPTIONS_HPP
