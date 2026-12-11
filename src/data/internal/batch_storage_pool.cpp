#include <data/internal/batch_storage_pool.hpp>

#include <core/layout.hpp>
#include <core/shape.hpp>
#include <core/storage.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace kl
{

    BatchStoragePool::BatchStoragePool(
        std::size_t capacity,
        std::size_t batch_size,
        std::size_t channels,
        std::size_t height,
        std::size_t width,
        DType input_dtype,
        Device device,
        MemoryType memory_type)
        : capacity_(
              capacity),
          batch_size_(
              batch_size),
          channels_(
              channels),
          height_(
              height),
          width_(
              width),
          input_dtype_(
              input_dtype),
          device_(
              device),
          memory_type_(
              memory_type)
    {
        if (capacity_ == 0)
        {
            throw std::runtime_error(
                "BatchStoragePool capacity must be greater than zero");
        }

        if (batch_size_ == 0)
        {
            throw std::runtime_error("BatchStoragePool batch size must be greater than zero");
        }

        if (channels_ == 0 ||
            height_ == 0 ||
            width_ == 0)
        {
            throw std::runtime_error(
                "BatchStoragePool dimensions must be greater than zero");
        }
    }

    std::shared_ptr<BatchStorage> BatchStoragePool::acquire()
    {
        std::unique_ptr<BatchStorage> storage;

        {
            std::unique_lock lock(mutex_);

            condition_.wait(
                lock,
                [this]
                {
                    return closed_ || !available_.empty() || allocated_count_ < capacity_;
                });

            if (closed_)
            {
                throw std::runtime_error(
                    "BatchStoragePool is closed");
            }

            if (!available_.empty())
            {
                storage = std::move(available_.back());
                available_.pop_back();
            }
            else
            {
                storage = create_storage();
                ++allocated_count_;
            }
        }

        std::weak_ptr<BatchStoragePool> weak_pool = shared_from_this();

        auto batch = std::shared_ptr<BatchStorage>(
            storage.release(),
            [weak_pool](BatchStorage *value)
            {
                std::unique_ptr<BatchStorage> storage(value);
                if (auto pool = weak_pool.lock())
                {
                    pool->release(std::move(storage));
                }
            });

        const std::size_t input_dims[]{batch_size_, channels_, height_, width_};
        if (!std::ranges::equal(input_dims, batch->inputs.shape().dims()))
        {
            batch->inputs.reshape_inplace({batch_size_, channels_, height_, width_});
        }
        batch->inputs.set_layout(Layout::NCHW);

        const std::size_t target_dims[]{batch_size_};
        if (!std::ranges::equal(target_dims, batch->targets.shape().dims()))
        {
            batch->targets.reshape_inplace({batch_size_});
        }
        batch->targets.set_layout(Layout::Unknown);
        batch->valid_sample_count = 0;
        return batch;
    }

    void BatchStoragePool::close()
    {
        {
            std::lock_guard<std::mutex> lock(
                mutex_);

            if (closed_)
            {
                return;
            }

            closed_ = true;
            allocated_count_ -= available_.size();
            available_.clear();
        }

        condition_.notify_all();
    }

    std::size_t
    BatchStoragePool::allocated_count() const
    {
        std::lock_guard<std::mutex> lock(
            mutex_);

        return allocated_count_;
    }

    std::size_t
    BatchStoragePool::available_count() const
    {
        std::lock_guard<std::mutex> lock(
            mutex_);

        return available_.size();
    }

    std::unique_ptr<BatchStorage> BatchStoragePool::create_storage() const
    {
        return std::make_unique<BatchStorage>(
            BatchStorage{
                Tensor(
                    Shape{
                        batch_size_,
                        channels_,
                        height_,
                        width_},
                    input_dtype_,
                    device_,
                    Layout::NCHW,
                    Storage::RowMajor,
                    memory_type_),

                Tensor(
                    Shape{
                        batch_size_},
                    DType::Int32,
                    device_,
                    Layout::Unknown,
                    Storage::RowMajor,
                    memory_type_)});
    }

    void BatchStoragePool::release(std::unique_ptr<BatchStorage> storage) noexcept
    {
        if (storage == nullptr)
        {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(
                mutex_);

            if (closed_)
            {
                if (allocated_count_ > 0)
                {
                    --allocated_count_;
                }

                return;
            }

            try
            {
                available_.push_back(std::move(storage));
            }
            catch (...)
            {
                // Free the slot when recycling it would require an allocation that failed.
                storage.reset();
                --allocated_count_;
            }
        }

        condition_.notify_one();
    }

}
