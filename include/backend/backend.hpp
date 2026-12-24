#ifndef KL_BACKEND_HPP
#define KL_BACKEND_HPP

#include <core/device.hpp>

#include <string_view>

namespace kl
{

    Device default_device();
    Device device_from_command_line(int argc, const char *const argv[]);

    namespace detail
    {
        [[noreturn]] void throw_backend_unavailable(DeviceType type, std::string_view operation);
    }

}

#endif // KL_BACKEND_HPP
