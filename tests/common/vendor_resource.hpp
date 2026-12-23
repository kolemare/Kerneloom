#ifndef KL_TEST_VENDOR_RESOURCE_HPP
#define KL_TEST_VENDOR_RESOURCE_HPP

#include <memory>
#include <type_traits>

namespace kl::test
{

    template <typename Handle, auto Destroy>
    struct VendorResourceDeleter
    {
        void operator()(Handle handle) const noexcept
        {
            static_cast<void>(Destroy(handle));
        }
    };

    template <typename Handle, auto Destroy>
    using VendorResource =
        std::unique_ptr<std::remove_pointer_t<Handle>, VendorResourceDeleter<Handle, Destroy>>;

    template <typename Handle, auto Destroy, typename Create, typename Check, typename... Args>
    VendorResource<Handle, Destroy> makeVendorResource(
        Create create, Check check, const char *operation, Args... args)
    {
        Handle handle = nullptr;
        check(create(&handle, args...), operation);
        return VendorResource<Handle, Destroy>(handle);
    }

}

#endif // KL_TEST_VENDOR_RESOURCE_HPP
