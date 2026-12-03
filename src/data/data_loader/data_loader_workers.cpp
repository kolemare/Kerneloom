#include "data/data_loader/data_loader_impl.hpp"

#include <core/synchronize.hpp>

#include <memory>
#include <optional>
#include <thread>
#include <utility>

namespace kl
{

    void DataLoader::Impl::start_workers()
    {
        workers_.reserve(
            options_.loader_workers);

        for (std::size_t i = 0;
             i < options_.loader_workers;
             ++i)
        {
            workers_.emplace_back(
                [this]()
                {
                    worker_loop();
                });
        }
    }

    void DataLoader::Impl::start_transfer_worker()
    {
        transfer_worker_ =
            std::thread(
                [this]()
                {
                    transfer_worker_loop();
                });
    }

    void DataLoader::Impl::request_stop()
    {
        {
            std::lock_guard lock(epoch_mutex_);
            stop_requested_.store(true);
        }

        if (host_queue_ !=
            nullptr)
        {
            host_queue_->close();
        }

        if (device_queue_ !=
            nullptr)
        {
            device_queue_->close();
        }

        if (host_batch_pool_ !=
            nullptr)
        {
            host_batch_pool_->close();
        }

        if (device_batch_pool_ !=
            nullptr)
        {
            device_batch_pool_->close();
        }

        epoch_cv_.notify_all();
    }

    void DataLoader::Impl::stop_workers()
    {
        request_stop();

        for (std::thread &worker :
             workers_)
        {
            if (worker.joinable())
            {
                worker.join();
            }
        }

        workers_.clear();

        if (transfer_worker_
                .joinable())
        {
            transfer_worker_
                .join();
        }
    }

    void DataLoader::Impl::worker_loop()
    {
        try
        {
            std::shared_ptr<EpochState>
                previous_epoch;

            while (!stop_requested_.load())
            {
                std::shared_ptr<EpochState>
                    epoch;

                {
                    std::unique_lock<std::mutex> lock(
                        epoch_mutex_);

                    epoch_cv_.wait(
                        lock,
                        [this, &previous_epoch]()
                        {
                            return stop_requested_
                                       .load() ||
                                   current_epoch_ !=
                                       previous_epoch;
                        });

                    if (stop_requested_.load())
                    {
                        return;
                    }

                    epoch =
                        current_epoch_;
                }

                previous_epoch =
                    epoch;

                while (!stop_requested_.load() &&
                       epoch->generation == generation_.load() &&
                       epoch->next_batch_to_prepare.load() < epoch->total_batches)
                {
                    // Every assigned index must already own a slot.
                    auto storage = host_batch_pool_->acquire(options_.batch_size);
                    if (epoch->generation != generation_.load())
                    {
                        break;
                    }

                    const std::size_t batch_index =
                        epoch
                            ->next_batch_to_prepare
                            .fetch_add(1);

                    if (batch_index >=
                        epoch->total_batches)
                    {
                        break;
                    }

                    prepare_host_batch(*epoch->order, batch_index, *storage);

                    if (epoch->generation != generation_.load())
                    {
                        break;
                    }

                    PreparedBatch prepared{
                        epoch->generation,
                        batch_index,
                        std::move(storage)};

                    if (!host_queue_->push(
                            std::move(
                                prepared)))
                    {
                        return;
                    }
                }
            }
        }
        catch (...)
        {
            if (!stop_requested_.load())
            {
                store_worker_exception(
                    std::current_exception());
            }

            request_stop();
        }
    }

    void DataLoader::Impl::transfer_worker_loop()
    {
        struct PendingUpload
        {
            std::shared_ptr<BatchStorage> host;
            std::shared_ptr<BatchStorage> device;
            std::shared_ptr<MemoryReservation> reservation;
        };
        std::unique_ptr<PendingUpload> upload;

        try
        {
            upload = std::make_unique<PendingUpload>();
            while (!stop_requested_.load())
            {
                std::optional<PreparedBatch>
                    prepared =
                        pop_next_host_batch();

                if (!prepared.has_value())
                {
                    return;
                }

                if (prepared->generation !=
                    generation_.load())
                {
                    continue;
                }

                std::shared_ptr<BatchStorage>
                    device_storage =
                        device_batch_pool_
                            ->acquire(
                                options_.batch_size);

                if (prepared->generation != generation_.load())
                {
                    continue;
                }

                upload->host = std::move(prepared->storage);
                upload->device = std::move(device_storage);
                transfer_stream_->copy_async(upload->device->inputs, upload->host->inputs);
                transfer_stream_->copy_async(upload->device->targets, upload->host->targets);
                transfer_stream_->synchronize();

                device_storage = std::move(upload->device);
                device_storage->valid_sample_count = upload->host->valid_sample_count;
                upload->host.reset();

                if (prepared->generation !=
                    generation_.load())
                {
                    continue;
                }

                PreparedBatch ready{
                    prepared->generation,
                    prepared->index,
                    std::move(
                        device_storage)};

                if (!device_queue_->push(
                        std::move(
                            ready)))
                {
                    return;
                }
            }
        }
        catch (...)
        {
            if (!stop_requested_.load())
            {
                store_worker_exception(
                    std::current_exception());
            }

            request_stop();

            if (upload && upload->host)
            {
                try
                {
                    transfer_stream_->synchronize();
                }
                catch (...)
                {
                    try
                    {
                        synchronize(device_);
                    }
                    catch (...)
                    {
                        // Keep potentially in-flight buffers and their reservation alive
                        // until process exit if the runtime cannot confirm completion.
                        upload->reservation = memory_reservation_;
                        static_cast<void>(upload.release());
                    }
                }
            }
        }
    }

}