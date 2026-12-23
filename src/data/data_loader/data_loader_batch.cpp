#include "data/data_loader/data_loader_impl.hpp"

#include <data/image_decoder.hpp>

#include <core/dtype.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace kl
{

    std::optional<DataLoader::Impl::PreparedBatch>
    DataLoader::Impl::pop_next_host_batch()
    {
        std::unique_lock lock(epoch_mutex_);
        const auto pending = pending_host_batches_.find(next_host_batch_index_);
        if (pending != pending_host_batches_.end())
        {
            PreparedBatch prepared = std::move(pending->second);
            pending_host_batches_.erase(pending);
            ++next_host_batch_index_;
            return prepared;
        }

        while (true)
        {
            lock.unlock();
            auto prepared = host_queue_->pop();
            if (!prepared)
            {
                return std::nullopt;
            }

            lock.lock();
            if (prepared->generation != generation_.load())
            {
                continue;
            }

            if (prepared->index == next_host_batch_index_)
            {
                ++next_host_batch_index_;
                return prepared;
            }

            pending_host_batches_.emplace(prepared->index, std::move(*prepared));
        }
    }

    void DataLoader::Impl::prepare_host_batch(
        const EpochState &epoch,
        std::size_t batch_index,
        BatchStorage &storage) const
    {
        const std::size_t begin =
            batch_index *
            options_.batch_size;

        const auto &epoch_samples = samples(epoch.split);
        const std::size_t remaining = epoch_samples.size() - begin;

        const std::size_t valid_sample_count =
            std::min(
                options_.batch_size,
                remaining);

        storage.valid_sample_count =
            valid_sample_count;

        if (valid_sample_count <
            options_.batch_size)
        {
            std::memset(
                storage.inputs.data(),
                0,
                storage.inputs.nbytes());

            std::memset(
                storage.targets.data(),
                0,
                storage.targets.nbytes());
        }

        std::byte *inputs_data =
            static_cast<std::byte *>(
                storage.inputs.data());

        std::int32_t *targets_data =
            static_cast<std::int32_t *>(
                storage.targets.data());

        const std::size_t image_bytes =
            transform_
                .output_numel() *
            dtype_size(
                options_
                    .input_dtype);

        ImageDecoder decoder;

        for (std::size_t n = 0;
             n < valid_sample_count;
             ++n)
        {
            const ImageSample &sample =
                epoch_samples[epoch.order[begin + n]];

            std::shared_ptr<const Image>
                image =
                    decoded_cache_
                        ->find(
                            sample.path);

            if (image ==
                nullptr)
            {
                image =
                    std::make_shared<Image>(
                        decoder.decode(
                            sample.path));

                decoded_cache_
                    ->insert(
                        sample.path,
                        image,
                        epoch.split == DataLoaderSplit::Train);
            }

            transform_.write_chw(
                *image,
                inputs_data +
                    n *
                        image_bytes,
                options_
                    .input_dtype);

            targets_data[n] =
                sample.label;
        }
    }

    void DataLoader::Impl::store_worker_exception(
        std::exception_ptr exception)
    {
        std::lock_guard<std::mutex> lock(
            exception_mutex_);

        if (worker_exception_ ==
            nullptr)
        {
            worker_exception_ =
                exception;
        }
    }

    void DataLoader::Impl::rethrow_worker_exception() const
    {
        std::lock_guard<std::mutex> lock(
            exception_mutex_);

        if (worker_exception_ !=
            nullptr)
        {
            std::rethrow_exception(
                worker_exception_);
        }
    }

}
