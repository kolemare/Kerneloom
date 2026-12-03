#include <backend/cuda/cuda_synchronize.cuh>

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace kl
{

    void cuda_synchronize()
    {
        const cudaError_t error =
            cudaDeviceSynchronize();

        if (error != cudaSuccess)
        {
            throw std::runtime_error(
                std::string(
                    "CUDA device synchronization failed: ") +
                cudaGetErrorString(error));
        }
    }

    void cuda_synchronize_default_stream()
    {
        const cudaError_t error =
            cudaStreamSynchronize(0);

        if (error != cudaSuccess)
        {
            throw std::runtime_error(
                std::string(
                    "CUDA default stream synchronization failed: ") +
                cudaGetErrorString(error));
        }
    }

}