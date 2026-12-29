#include <ops/add.hpp>

#include <backend/backend.hpp>
#include <ops/validation/add_validation.hpp>

#if defined(KL_ENABLE_CPU)
#include <kernels/cpu/elementwise/add_cpu_float32.hpp>
#endif

namespace kl
{

    void add(const Tensor &lhs, const Tensor &rhs, Tensor &output)
    {
        validate_add_inputs(lhs, rhs, output);

#if defined(KL_ENABLE_CPU)
        add_cpu_float32(lhs, rhs, output);
#else
        detail::throw_backend_unavailable(DeviceType::CPU, "add");
#endif
    }

}
