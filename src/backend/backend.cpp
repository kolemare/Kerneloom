#include <backend/backend.hpp>

#include <array>
#include <stdexcept>
#include <string>

namespace kl
{

    namespace
    {
        struct Backend
        {
            DeviceType type;
            std::string_view name;
            std::string_view number;
        };

        constexpr std::array enabled_backends{
#if defined(KL_ENABLE_CPU)
            Backend{DeviceType::CPU, "cpu", "0"},
#endif
#if defined(KL_ENABLE_CUDA)
            Backend{DeviceType::CUDA, "cuda", "1"},
#endif
#if defined(KL_ENABLE_ROCM)
            Backend{DeviceType::ROCM, "rocm", "2"},
#endif
        };
    }

    Device default_device()
    {
        if (enabled_backends.size() == 1)
        {
            return Device(enabled_backends.front().type);
        }
        throw std::runtime_error("Multiple compute backends are enabled. Select a device explicitly.");
    }

    Device device_from_command_line(int argc, const char *const argv[])
    {
        if (enabled_backends.size() == 1)
        {
            return default_device();
        }

        if (argc == 2)
        {
            const std::string_view argument = argv[1];
            for (const Backend &backend : enabled_backends)
            {
                if (argument == backend.name || argument == backend.number)
                {
                    return Device(backend.type);
                }
            }
        }

        std::string usage = "Usage: kerneloom <";
        for (const Backend &backend : enabled_backends)
        {
            usage += backend.name;
            usage += '|';
            usage += backend.number;
            usage += '|';
        }
        usage.back() = '>';
        throw std::invalid_argument(usage);
    }

    void detail::throw_backend_unavailable(DeviceType type, std::string_view operation)
    {
        throw std::runtime_error(std::string(operation) + ": " + to_string(type) + " backend is not enabled");
    }

}
