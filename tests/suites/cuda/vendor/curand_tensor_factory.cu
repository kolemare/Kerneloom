#include "suites/cuda/vendor/curand_tensor_factory.cuh"

#ifdef KL_ENABLE_CUDA

#include <core/device.hpp>
#include <core/dtype.hpp>
#include <core/tensor.hpp>

#include <cuda_runtime.h>
#include <curand.h>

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

        void check_cuda(
            const cudaError_t error,
            const char *message)
        {
            if (error != cudaSuccess)
            {
                throw std::runtime_error(
                    std::string(message) + ": " +
                    cudaGetErrorString(error));
            }
        }

        void check_curand(
            const curandStatus_t status,
            const char *message)
        {
            if (status != CURAND_STATUS_SUCCESS)
            {
                throw std::runtime_error(
                    message);
            }
        }

        void scaleRandomCudaFloat32(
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

            detail::scaleRandomFloat32Kernel<<<grid, block>>>(
                static_cast<float *>(tensor.data()),
                size,
                static_cast<float>(min_value),
                static_cast<float>(max_value - min_value));

            check_cuda(
                cudaGetLastError(),
                "CUDA random tensor scale kernel launch failed");
        }

    }

    Tensor makeRandomCudaTensorFloat32(
        Shape shape,
        double min_value,
        double max_value,
        unsigned int seed)
    {
        Tensor tensor(
            std::move(shape),
            DType::Float32,
            Device::cuda());

        const auto generator = makeVendorResource<curandGenerator_t, curandDestroyGenerator>(
            curandCreateGenerator, check_curand, "cuRAND generator creation failed", CURAND_RNG_PSEUDO_DEFAULT);
        check_curand(
            curandSetPseudoRandomGeneratorSeed(generator.get(), static_cast<unsigned long long>(seed)),
            "cuRAND seed setup failed");

        check_curand(
            curandGenerateUniform(
                generator.get(),
                static_cast<float *>(tensor.data()),
                tensor.numel()),
            "cuRAND uniform generation failed");

        scaleRandomCudaFloat32(
            tensor,
            min_value,
            max_value);

        return tensor;
    }

}

#endif // KL_ENABLE_CUDA