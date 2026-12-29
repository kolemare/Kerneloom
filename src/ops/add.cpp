#include <ops/add.hpp>

#include <backend/backend.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/elementwise/add_cpu_float32.hpp>
#endif

#include <stdexcept>

namespace kl
{

    void add(const Tensor &lhs, const Tensor &rhs, Tensor &output)
    {
        if (lhs.device().type() != DeviceType::CPU || rhs.device().type() != DeviceType::CPU ||
            output.device().type() != DeviceType::CPU)
        {
            throw std::invalid_argument("add currently supports only CPU tensors");
        }

        if (lhs.shape() != rhs.shape() || lhs.shape() != output.shape())
        {
            throw std::invalid_argument("add expects inputs and output with the same shape");
        }

        if (lhs.dtype() != DType::Float32 || rhs.dtype() != DType::Float32 ||
            output.dtype() != DType::Float32)
        {
            throw std::invalid_argument("add currently supports only Float32 tensors");
        }

        if (lhs.storage() != Storage::RowMajor || rhs.storage() != Storage::RowMajor ||
            output.storage() != Storage::RowMajor)
        {
            throw std::invalid_argument("add currently supports only RowMajor tensors");
        }

#if defined(KL_ENABLE_CPU)
        add_cpu_float32(lhs, rhs, output);
#else
        detail::throw_backend_unavailable(DeviceType::CPU, "add");
#endif
    }

}
