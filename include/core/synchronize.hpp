#ifndef KL_SYNCHRONIZE_HPP
#define KL_SYNCHRONIZE_HPP

#include <core/device.hpp>

namespace kl
{

    void synchronize(
        Device device);

    void synchronize_default_stream(
        Device device);

}

#endif // KL_SYNCHRONIZE_HPP
