#include <ops/validation/add_validation.hpp>

#include <stdexcept>

namespace kl
{

    void validate_add_inputs(const Tensor &lhs, const Tensor &rhs, const Tensor &output)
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
    }

}
