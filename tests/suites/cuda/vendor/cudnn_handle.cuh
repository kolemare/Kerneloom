#ifndef KL_TEST_CUDNN_HANDLE_HPP
#define KL_TEST_CUDNN_HANDLE_HPP

#ifdef KL_ENABLE_CUDA

#include "common/vendor_resource.hpp"

#include <cudnn.h>

#include <stdexcept>
#include <string>

namespace kl::test
{

    inline void check_cudnn(cudnnStatus_t status, const char *message)
    {
        if (status != CUDNN_STATUS_SUCCESS)
        {
            throw std::runtime_error(std::string(message) + " (" + cudnnGetErrorString(status) + ")");
        }
    }

    class CudnnHandle
    {
    public:
        CudnnHandle() = default;
        CudnnHandle(const CudnnHandle &) = delete;

        CudnnHandle &operator=(const CudnnHandle &) = delete;

        [[nodiscard]] cudnnHandle_t get() const
        {
            return handle_.get();
        }

    private:
        VendorResource<cudnnHandle_t, cudnnDestroy> handle_ =
            makeVendorResource<cudnnHandle_t, cudnnDestroy>(
                cudnnCreate, check_cudnn, "Failed to create cuDNN handle");
    };

}

#endif // KL_ENABLE_CUDA

#endif // KL_TEST_CUDNN_HANDLE_HPP
