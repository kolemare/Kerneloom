#ifndef KL_BATCHNORM2D_OPTIONS_HPP
#define KL_BATCHNORM2D_OPTIONS_HPP

namespace kl
{

    struct BatchNorm2dOptions
    {
        float epsilon = 1.0e-5f;
        // Fraction of the new batch statistics in each running-statistics update.
        float momentum = 0.1f;
    };

}

#endif // KL_BATCHNORM2D_OPTIONS_HPP
