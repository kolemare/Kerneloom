#include "suites/rocm/vendor/hiprand_tensor_factory.hiph"

#ifdef KL_ENABLE_ROCM

#include <core/device.hpp>
#include <core/dtype.hpp>
#include <core/tensor.hpp>

#include <hip/hip_runtime.h>
#include <hiprand/hiprand.h>

#include "common/scale_random_tensor.hpp"
#include "common/vendor_resource.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace kl::test
{

    namespace
    {

        void check_hip(
            const hipError_t error,
            const char *message)
        {
            if (error != hipSuccess)
            {
                throw std::runtime_error(
                    std::string(message) + ": " +
                    hipGetErrorString(error));
            }
        }

        void check_hiprand(
            const hiprandStatus_t status,
            const char *message)
        {
            if (status != HIPRAND_STATUS_SUCCESS)
            {
                throw std::runtime_error(
                    message);
            }
        }

        void scaleRandomRocmFloat32(
            Tensor &tensor,
            const double min_value,
            const double max_value)
        {
            constexpr int block_size =
                256;

            const std::size_t size =
                tensor.numel();

            const dim3 block(
                block_size);

            const dim3 grid(
                static_cast<unsigned int>(
                    (size + block_size - 1) /
                    block_size));

            hipLaunchKernelGGL(
                detail::scaleRandomFloat32Kernel,
                grid,
                block,
                0,
                0,
                static_cast<float *>(tensor.data()),
                size,
                static_cast<float>(min_value),
                static_cast<float>(max_value - min_value));

            check_hip(
                hipGetLastError(),
                "ROCm random tensor scale kernel launch failed");
        }

    }

    Tensor makeRandomRocmTensorFloat32(
        Shape shape,
        double min_value,
        double max_value,
        unsigned int seed)
    {
        Tensor tensor(
            std::move(shape),
            DType::Float32,
            Device::rocm());

        const auto generator = makeVendorResource<hiprandGenerator_t, hiprandDestroyGenerator>(
            hiprandCreateGenerator, check_hiprand, "hipRAND generator creation failed", HIPRAND_RNG_PSEUDO_DEFAULT);
        check_hiprand(
            hiprandSetPseudoRandomGeneratorSeed(generator.get(), static_cast<unsigned long long>(seed)),
            "hipRAND seed setup failed");

        check_hiprand(
            hiprandGenerateUniform(
                generator.get(),
                static_cast<float *>(tensor.data()),
                tensor.numel()),
            "hipRAND uniform generation failed");

        scaleRandomRocmFloat32(
            tensor,
            min_value,
            max_value);

        return tensor;
    }

}

#endif // KL_ENABLE_ROCM