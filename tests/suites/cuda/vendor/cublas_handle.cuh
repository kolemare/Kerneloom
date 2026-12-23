#ifndef KL_TEST_CUBLAS_HANDLE_HPP
#define KL_TEST_CUBLAS_HANDLE_HPP

#ifdef KL_ENABLE_CUDA

#include "common/vendor_resource.hpp"

#include <cublas_v2.h>

#include <stdexcept>

namespace kl::test
{

    inline void check_cublas(cublasStatus_t status, const char *message)
    {
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            throw std::runtime_error(message);
        }
    }

    class CublasHandle
    {
    public:
        CublasHandle() = default;
        CublasHandle(const CublasHandle &) = delete;
        CublasHandle &operator=(const CublasHandle &) = delete;

        [[nodiscard]] cublasHandle_t get() const
        {
            return handle_.get();
        }

    private:
        VendorResource<cublasHandle_t, cublasDestroy> handle_ =
            makeVendorResource<cublasHandle_t, cublasDestroy>(
                cublasCreate, check_cublas, "Failed to create cuBLAS handle");
    };

}

#endif // KL_ENABLE_CUDA

#endif // KL_TEST_CUBLAS_HANDLE_HPP
