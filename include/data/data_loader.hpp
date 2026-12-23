#ifndef KL_DATA_LOADER_HPP
#define KL_DATA_LOADER_HPP

#include <data/batch.hpp>
#include <data/data_loader/data_loader_memory_budget.hpp>
#include <data/data_loader/data_loader_options.hpp>
#include <data/image_sample.hpp>
#include <data/image_transform.hpp>
#include <data/memory_plan.hpp>

#include <core/device.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace kl
{

    enum class DataLoaderSplit
    {
        Train,
        Validation
    };

    class DataLoader
    {
    public:
        static void reset_default_budgets();

        DataLoader(
            std::vector<ImageSample> samples,
            ImageTransform transform,
            Device device,
            DataLoaderOptions options = {});

        DataLoader(
            std::vector<ImageSample> samples,
            ImageTransform transform,
            Device device,
            DataLoaderOptions options,
            std::shared_ptr<DataLoaderMemoryBudget> memory_budget);

        DataLoader(
            std::vector<ImageSample> train_samples,
            std::vector<ImageSample> validation_samples,
            ImageTransform transform,
            Device device,
            DataLoaderOptions options = {},
            std::shared_ptr<DataLoaderMemoryBudget> memory_budget = {});

        ~DataLoader();

        DataLoader(const DataLoader &) =
            delete;

        DataLoader &operator=(
            const DataLoader &) =
            delete;

        DataLoader(
            DataLoader &&) noexcept;

        DataLoader &operator=(
            DataLoader &&) noexcept;

        // One consumer controls the active split. Release consumed batches
        // before switching splits so their storage can return to the pool.
        void begin_epoch(DataLoaderSplit split);

        void reset_epoch();

        bool has_validation_split() const;

        // Reservation and prefetch start here or on the first next().
        void start();

        bool started() const;

        // Builds a zero-filled batch in the configured format without starting prefetch.
        Batch make_synthetic_batch() const;

        bool has_next() const;

        Batch next();

        std::size_t sample_count() const;

        std::size_t batch_size() const;

        std::size_t batch_count() const;

        std::size_t host_prefetched_batch_count() const;

        std::size_t device_prefetched_batch_count() const;

        std::size_t decoded_cache_image_count() const;

        std::size_t decoded_cache_used_bytes() const;

        std::uint64_t decoded_cache_hit_count() const;

        std::uint64_t decoded_cache_miss_count() const;

        std::size_t pooled_host_batch_count() const;

        std::size_t available_pooled_host_batch_count() const;

        std::size_t pooled_device_batch_count() const;

        std::size_t available_pooled_device_batch_count() const;

        // Available after the loader starts.
        const MemoryPlan &memory_plan() const;

    private:
        class Impl;

        std::unique_ptr<Impl> impl_;
    };

}

#endif // KL_DATA_LOADER_HPP
