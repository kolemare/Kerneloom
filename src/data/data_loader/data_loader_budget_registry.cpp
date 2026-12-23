#include "data/data_loader/data_loader_impl.hpp"

#include <stdexcept>

namespace kl::data_loader_internal
{

    std::mutex &default_budget_mutex()
    {
        static std::mutex mutex;

        return mutex;
    }

    std::weak_ptr<DataLoaderMemoryBudget> &
    default_budget_storage(
        Device device)
    {
        static std::weak_ptr<DataLoaderMemoryBudget>
            cpu_budget;

        static std::weak_ptr<DataLoaderMemoryBudget>
            cuda_budget;

        static std::weak_ptr<DataLoaderMemoryBudget>
            rocm_budget;

        switch (device.type())
        {
        case DeviceType::CPU:
            return cpu_budget;

        case DeviceType::CUDA:
            return cuda_budget;

        case DeviceType::ROCM:
            return rocm_budget;

        default:
            throw std::runtime_error(
                "unsupported DataLoader default memory budget device");
        }
    }

    std::shared_ptr<DataLoaderMemoryBudget>
    default_data_loader_memory_budget(
        Device device,
        const MemoryPolicy &policy)
    {
        std::lock_guard<std::mutex> lock(
            default_budget_mutex());

        auto &slot = default_budget_storage(device);
        if (auto budget = slot.lock())
        {
            return budget;
        }

        auto budget = std::make_shared<DataLoaderMemoryBudget>(device, policy);
        slot = budget;
        return budget;
    }

    void reset_default_budgets()
    {
        std::lock_guard<std::mutex> lock(
            default_budget_mutex());

        default_budget_storage(
            Device::cpu())
            .reset();

        default_budget_storage(
            Device::cuda())
            .reset();

        default_budget_storage(
            Device::rocm())
            .reset();
    }

}
