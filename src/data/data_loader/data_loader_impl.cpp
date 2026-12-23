#include "data/data_loader/data_loader_impl.hpp"

#include <core/dtype.hpp>
#include <core/memory_type.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kl
{

    namespace
    {

        MemoryType host_memory_type(
            Device device,
            bool pin_host_memory)
        {
            if (!pin_host_memory)
            {
                return MemoryType::Default;
            }

            switch (device.type())
            {
            case DeviceType::CPU:
                return MemoryType::Default;

            case DeviceType::CUDA:
                return MemoryType::CudaPinnedHost;

            case DeviceType::ROCM:
                return MemoryType::RocmPinnedHost;

            default:
                return MemoryType::Default;
            }
        }

    }

    DataLoader::Impl::EpochState::EpochState(
        std::size_t generation,
        DataLoaderSplit split,
        std::vector<std::size_t> order,
        std::size_t total_batches)
        : generation(
              generation),
          split(split),
          order(
              std::move(order)),
          total_batches(
              total_batches)
    {
    }

    DataLoader::Impl::Impl(
        std::vector<ImageSample> samples,
        std::optional<std::vector<ImageSample>> validation_samples,
        ImageTransform transform,
        Device device,
        DataLoaderOptions options,
        std::shared_ptr<DataLoaderMemoryBudget> memory_budget)
        : samples_(
              std::move(samples)),
          validation_samples_(std::move(validation_samples)),
          transform_(
              std::move(transform)),
          device_(
              device),
          options_(
              options),
          memory_budget_(std::move(memory_budget))
    {
        if (samples_.empty())
        {
            throw std::runtime_error(
                "DataLoader received an empty dataset");
        }

        if (validation_samples_ && validation_samples_->empty())
        {
            throw std::runtime_error(
                "DataLoader received an empty validation dataset");
        }

        if (options_.batch_size == 0)
        {
            throw std::runtime_error(
                "DataLoader batch size must be greater than zero");
        }

        if (options_.loader_workers == 0)
        {
            throw std::runtime_error(
                "DataLoader worker count must be greater than zero");
        }

        if (memory_budget_ && memory_budget_->device().type() != device_.type())
        {
            throw std::runtime_error(
                "DataLoader memory budget device does not match DataLoader device");
        }

        total_batches_ = batch_count(active_split_);
    }

    void DataLoader::Impl::initialize_pipeline()
    {
        const std::size_t batch_bytes =
            options_.batch_size *
                transform_
                    .output_numel() *
                dtype_size(
                    options_
                        .input_dtype) +
            options_.batch_size *
                dtype_size(
                    DType::Int32);

        const bool uses_device =
            device_.type() !=
            DeviceType::CPU;

        auto memory_budget = memory_budget_
            ? memory_budget_
            : data_loader_internal::default_data_loader_memory_budget(device_, options_.memory);

        auto reservation = std::make_shared<MemoryReservation>();
        reservation->value = options_.automatic_memory_planning
            ? memory_budget->reserve_auto(batch_bytes, options_.loader_workers, uses_device)
            : memory_budget->reserve_manual(
                  batch_bytes,
                  options_.decoded_cache_bytes,
                  options_.host_prefetch_batches,
                  options_.device_prefetch_batches,
                  options_.loader_workers,
                  uses_device);
        reservation->budget = std::move(memory_budget);
        const MemoryPlan &plan = reservation->value.plan;

        decoded_cache_ = std::make_unique<DecodedImageCache>(plan.decoded_cache_bytes);

        host_queue_ = std::make_unique<BlockingQueue<PreparedBatch>>(plan.host_prefetch_batches);

        host_batch_pool_ = std::make_shared<BatchStoragePool>(
            plan.host_prefetch_batches + options_.loader_workers,
            options_.batch_size,
            transform_.output_channels(),
            transform_.output_height(),
            transform_.output_width(),
            options_.input_dtype,
            Device::cpu(),
            host_memory_type(device_, options_.pin_host_memory));

        if (uses_device)
        {
            device_queue_ = std::make_unique<BlockingQueue<PreparedBatch>>(plan.device_prefetch_batches);

            device_batch_pool_ = std::make_shared<BatchStoragePool>(
                plan.device_prefetch_batches + 1,
                options_.batch_size,
                transform_.output_channels(),
                transform_.output_height(),
                transform_.output_width(),
                options_.input_dtype,
                device_);

            transfer_stream_ =
                std::make_unique<TransferStream>(
                    device_);
        }

        memory_reservation_ = std::move(reservation);
        start_workers();
        if (uses_device)
        {
            start_transfer_worker();
        }
    }

    DataLoader::Impl::~Impl()
    {
        stop_workers();
    }

    void DataLoader::Impl::reset_epoch()
    {
        begin_epoch(active_split_);
    }

    bool DataLoader::Impl::has_validation_split() const
    {
        return validation_samples_.has_value();
    }

    void DataLoader::Impl::start()
    {
        rethrow_worker_exception();
        if (started())
        {
            return;
        }

        if (!current_epoch_)
        {
            begin_epoch(active_split_);
        }

        try
        {
            initialize_pipeline();
            started_.store(true);
        }
        catch (...)
        {
            store_worker_exception(std::current_exception());
            stop_workers();
            host_queue_.reset();
            device_queue_.reset();
            host_batch_pool_.reset();
            device_batch_pool_.reset();
            transfer_stream_.reset();
            decoded_cache_.reset();
            memory_reservation_.reset();
            throw;
        }
    }

    bool DataLoader::Impl::started() const
    {
        return started_.load();
    }

    Batch DataLoader::Impl::make_synthetic_batch() const
    {
        Tensor inputs(
            {options_.batch_size, transform_.output_channels(),
             transform_.output_height(), transform_.output_width()},
            options_.input_dtype, Device::cpu(), Layout::NCHW);
        Tensor targets({options_.batch_size}, DType::Int32);

        std::memset(inputs.data(), 0, inputs.nbytes());
        std::memset(targets.data(), 0, targets.nbytes());
        if (device_.type() != DeviceType::CPU)
        {
            return Batch(inputs.to(device_), targets.to(device_), options_.batch_size);
        }
        return Batch(std::move(inputs), std::move(targets), options_.batch_size);
    }

    const std::vector<ImageSample> &DataLoader::Impl::samples(DataLoaderSplit split) const
    {
        if (split == DataLoaderSplit::Train)
        {
            return samples_;
        }

        if (split == DataLoaderSplit::Validation && validation_samples_)
        {
            return *validation_samples_;
        }

        throw std::invalid_argument("DataLoader split is unavailable");
    }

    DataLoaderSplitOptions DataLoader::Impl::split_options(DataLoaderSplit split) const
    {
        return split == DataLoaderSplit::Train
            ? DataLoaderSplitOptions{options_.shuffle, options_.drop_last}
            : options_.validation;
    }

    void DataLoader::Impl::begin_epoch(DataLoaderSplit split)
    {
        rethrow_worker_exception();

        std::vector<std::size_t> order(
            samples(split).size());

        std::iota(
            order.begin(),
            order.end(),
            0);

        const std::size_t previous_generation = generation_.load();
        std::size_t &split_epoch_count = split == DataLoaderSplit::Train
            ? train_epoch_count_
            : validation_epoch_count_;
        if (split_options(split).shuffle)
        {
            std::mt19937 generator(
                options_.seed +
                static_cast<std::uint32_t>(
                    split_epoch_count));

            std::shuffle(
                order.begin(),
                order.end(),
                generator);
        }

        auto next_epoch = std::make_shared<EpochState>(
            previous_generation + 1,
            split,
            std::move(order),
            batch_count(split));

        {
            std::lock_guard lock(epoch_mutex_);
            generation_.store(next_epoch->generation);
            next_host_batch_index_ = 0;
            pending_host_batches_.clear();
            if (host_queue_)
            {
                host_queue_->clear();
            }
            if (device_queue_)
            {
                device_queue_->clear();
            }
            active_split_ = split;
            ++split_epoch_count;
            total_batches_ = next_epoch->total_batches;
            next_batch_to_return_ = 0;
            current_epoch_ = std::move(next_epoch);
        }

        epoch_cv_.notify_all();
    }

    bool DataLoader::Impl::has_next() const
    {
        return next_batch_to_return_ <
               total_batches_;
    }

    Batch DataLoader::Impl::next()
    {
        if (!has_next())
        {
            rethrow_worker_exception();
            throw std::runtime_error(
                "DataLoader::next called without remaining batch");
        }

        start();

        for (;;)
        {
            auto prepared = device_queue_ ? device_queue_->pop() : pop_next_host_batch();
            if (!prepared)
            {
                rethrow_worker_exception();
                throw std::runtime_error(
                    "DataLoader queue closed before expected batch was produced");
            }
            if (prepared->generation == generation_.load())
            {
                ++next_batch_to_return_;
                return Batch(std::move(prepared->storage));
            }
        }
    }

    std::size_t DataLoader::Impl::sample_count() const
    {
        return samples(active_split_).size();
    }

    std::size_t DataLoader::Impl::batch_size() const
    {
        return options_.batch_size;
    }

    std::size_t DataLoader::Impl::batch_count() const
    {
        return total_batches_;
    }

    std::size_t DataLoader::Impl::batch_count(DataLoaderSplit split) const
    {
        const std::size_t count = samples(split).size();
        return count / options_.batch_size +
               (!split_options(split).drop_last && count % options_.batch_size != 0);
    }

    std::size_t DataLoader::Impl::host_prefetched_batch_count() const
    {
        return started() ? host_queue_->size() : 0;
    }

    std::size_t DataLoader::Impl::device_prefetched_batch_count() const
    {
        return started() && device_queue_ ? device_queue_->size() : 0;
    }

    std::size_t DataLoader::Impl::decoded_cache_image_count() const
    {
        return started() ? decoded_cache_->image_count() : 0;
    }

    std::size_t DataLoader::Impl::decoded_cache_used_bytes() const
    {
        return started() ? decoded_cache_->used_bytes() : 0;
    }

    std::uint64_t DataLoader::Impl::decoded_cache_hit_count() const
    {
        return started() ? decoded_cache_->hit_count() : 0;
    }

    std::uint64_t DataLoader::Impl::decoded_cache_miss_count() const
    {
        return started() ? decoded_cache_->miss_count() : 0;
    }

    std::size_t DataLoader::Impl::pooled_host_batch_count() const
    {
        return started() ? host_batch_pool_->allocated_count() : 0;
    }

    std::size_t DataLoader::Impl::available_pooled_host_batch_count() const
    {
        return started() ? host_batch_pool_->available_count() : 0;
    }

    std::size_t DataLoader::Impl::pooled_device_batch_count() const
    {
        return started() && device_batch_pool_ ? device_batch_pool_->allocated_count() : 0;
    }

    std::size_t DataLoader::Impl::available_pooled_device_batch_count() const
    {
        return started() && device_batch_pool_ ? device_batch_pool_->available_count() : 0;
    }

    const MemoryPlan &DataLoader::Impl::memory_plan() const
    {
        if (!started())
        {
            throw std::logic_error("DataLoader memory plan is available after start");
        }
        return memory_reservation_->value.plan;
    }

}
