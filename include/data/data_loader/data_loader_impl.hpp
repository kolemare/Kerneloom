#ifndef KL_DATA_LOADER_IMPL_HPP
#define KL_DATA_LOADER_IMPL_HPP

#include <data/data_loader.hpp>

#include <data/internal/batch_storage.hpp>
#include <data/internal/batch_storage_pool.hpp>
#include <data/internal/blocking_queue.hpp>
#include <data/internal/decoded_image_cache.hpp>

#include <core/transfer_stream.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace kl
{

    namespace data_loader_internal
    {

        std::shared_ptr<DataLoaderMemoryBudget>
        default_data_loader_memory_budget(
            Device device,
            const MemoryPolicy &policy);

        void reset_default_budgets();

    }

    class DataLoader::Impl
    {
    public:
        struct EpochState
        {
            EpochState(
                std::size_t generation,
                DataLoaderSplit split,
                std::vector<std::size_t> order,
                std::size_t total_batches);

            std::size_t generation;

            DataLoaderSplit split;

            const std::vector<std::size_t> order;

            std::size_t total_batches;

            std::atomic<std::size_t>
                next_batch_to_prepare{0};
        };

        struct PreparedBatch
        {
            std::size_t generation;
            std::size_t index;
            std::shared_ptr<BatchStorage> storage;
        };

        struct MemoryReservation
        {
            MemoryReservation() = default;
            MemoryReservation(const MemoryReservation &) = delete;
            MemoryReservation &operator=(const MemoryReservation &) = delete;

            ~MemoryReservation()
            {
                if (budget)
                {
                    budget->release(value);
                }
            }

            std::shared_ptr<DataLoaderMemoryBudget> budget;
            DataLoaderMemoryReservation value;
        };

        Impl(
            std::vector<ImageSample> samples,
            std::optional<std::vector<ImageSample>> validation_samples,
            ImageTransform transform,
            Device device,
            DataLoaderOptions options,
            std::shared_ptr<DataLoaderMemoryBudget> memory_budget);

        ~Impl();

        void begin_epoch(DataLoaderSplit split);

        void reset_epoch();

        bool has_validation_split() const;

        void start();

        bool started() const;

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

        const MemoryPlan &memory_plan() const;

    private:
        void initialize_pipeline();

        const std::vector<ImageSample> &samples(DataLoaderSplit split) const;

        DataLoaderSplitOptions split_options(DataLoaderSplit split) const;

        std::size_t batch_count(DataLoaderSplit split) const;

        void start_workers();

        void request_stop();

        void stop_workers();

        void worker_loop();

        void start_transfer_worker();

        void transfer_worker_loop();

        std::optional<PreparedBatch> pop_next_host_batch();

        void prepare_host_batch(
            const EpochState &epoch,
            std::size_t batch_index,
            BatchStorage &storage) const;

        void store_worker_exception(
            std::exception_ptr exception);

        void rethrow_worker_exception() const;

    private:
        std::vector<ImageSample> samples_;

        std::optional<std::vector<ImageSample>> validation_samples_;

        ImageTransform transform_;

        Device device_;

        DataLoaderOptions options_;

        std::shared_ptr<DataLoaderMemoryBudget> memory_budget_;

        std::shared_ptr<MemoryReservation> memory_reservation_;

        std::atomic<bool> started_{false};

        DataLoaderSplit active_split_ = DataLoaderSplit::Train;
        std::size_t train_epoch_count_ = 0;
        std::size_t validation_epoch_count_ = 0;

        std::atomic<std::size_t> generation_{
            0};

        std::size_t next_batch_to_return_ =
            0;

        std::size_t total_batches_ =
            0;

        std::atomic<bool> stop_requested_{
            false};

        std::unique_ptr<
            BlockingQueue<PreparedBatch>>
            host_queue_;

        std::unique_ptr<
            BlockingQueue<PreparedBatch>>
            device_queue_;

        std::vector<std::thread> workers_;

        std::thread transfer_worker_;

        std::shared_ptr<BatchStoragePool>
            host_batch_pool_;

        std::shared_ptr<BatchStoragePool>
            device_batch_pool_;

        std::unique_ptr<TransferStream>
            transfer_stream_;

        mutable std::mutex epoch_mutex_;

        std::condition_variable epoch_cv_;

        std::shared_ptr<EpochState>
            current_epoch_;

        std::size_t next_host_batch_index_ = 0;
        std::map<std::size_t, PreparedBatch> pending_host_batches_;

        std::unique_ptr<DecodedImageCache>
            decoded_cache_;

        mutable std::mutex exception_mutex_;

        std::exception_ptr worker_exception_;
    };

}

#endif // KL_DATA_LOADER_IMPL_HPP
