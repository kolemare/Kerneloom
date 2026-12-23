#include <data/data_loader.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace
{

    constexpr std::size_t batch_size = 4;
    constexpr std::size_t image_elements = 3 * 2 * 2;

    class TemporaryImages
    {
    public:
        TemporaryImages()
        {
            auto pattern =
                (std::filesystem::temp_directory_path() / "kerneloom-loader-XXXXXX").string();
            const char *directory = ::mkdtemp(pattern.data());
            if (directory == nullptr)
            {
                throw std::runtime_error("could not create a temporary dataset directory");
            }
            directory_ = directory;
        }

        ~TemporaryImages()
        {
            std::error_code error;
            std::filesystem::remove_all(directory_, error);
        }

        std::vector<kl::ImageSample> samples(std::int32_t first_label, std::size_t count) const
        {
            std::vector<kl::ImageSample> result;
            result.reserve(count);
            for (std::size_t index = 0; index < count; ++index)
            {
                const auto label = first_label + static_cast<std::int32_t>(index);
                const auto path = directory_ / (std::to_string(label) + ".ppm");
                std::array<char, image_elements> pixels;
                pixels.fill(static_cast<char>(label));

                std::ofstream file(path, std::ios::binary);
                file << "P6\n2 2\n255\n";
                file.write(pixels.data(), static_cast<std::streamsize>(pixels.size()));
                file.close();
                if (!file)
                {
                    throw std::runtime_error("could not write a fixture image");
                }

                result.push_back({path, label});
            }
            return result;
        }

    private:
        std::filesystem::path directory_;
    };

    void expect_batch_data(const kl::Batch &batch, std::size_t valid_sample_count)
    {
        ASSERT_EQ(batch.valid_sample_count(), valid_sample_count);
        ASSERT_EQ(batch.inputs().shape(), (kl::Shape{batch_size, 3, 2, 2}));
        ASSERT_EQ(batch.inputs().layout(), kl::Layout::NCHW);
        ASSERT_EQ(batch.targets().shape(), (kl::Shape{batch_size}));

        const auto *labels = static_cast<const std::int32_t *>(batch.targets().data());
        const auto *pixels = static_cast<const float *>(batch.inputs().data());
        for (std::size_t n = 0; n < batch_size; ++n)
        {
            if (n >= valid_sample_count)
            {
                EXPECT_EQ(labels[n], 0);
            }
            const float expected = n < valid_sample_count ? static_cast<float>(labels[n]) / 255.0f : 0.0f;
            for (std::size_t i = 0; i < image_elements; ++i)
            {
                EXPECT_FLOAT_EQ(pixels[n * image_elements + i], expected);
            }
        }
    }

}

TEST(DataLoaderCpu, ReusesBoundedStorageAcrossRepeatedSplitChanges)
{
    constexpr std::size_t train_sample_count = 41;
    constexpr std::size_t train_batch_count = train_sample_count / batch_size;
    constexpr std::size_t train_samples_per_epoch = train_batch_count * batch_size;
    constexpr std::int32_t first_validation_label = 101;
    constexpr std::size_t validation_sample_count = 23;
    constexpr std::size_t validation_batch_count = (validation_sample_count + batch_size - 1) / batch_size;
    constexpr std::size_t host_pool_capacity = 5;

    const TemporaryImages images;
    auto train = images.samples(1, train_sample_count);
    auto validation = images.samples(first_validation_label, validation_sample_count);

    kl::DataLoaderOptions options;
    options.batch_size = batch_size;
    options.loader_workers = 4;
    options.drop_last = true;
    options.validation.shuffle = true;
    options.automatic_memory_planning = false;
    options.host_prefetch_batches = 1;
    options.decoded_cache_bytes = train_samples_per_epoch * image_elements;

    const auto budget = std::make_shared<kl::DataLoaderMemoryBudget>(kl::Device::cpu());
    kl::DataLoader loader(
        std::move(train), std::move(validation), kl::ImageTransform(2, 2),
        kl::Device::cpu(), options, budget);

    ASSERT_TRUE(loader.has_validation_split());
    ASSERT_TRUE(loader.has_next());
    EXPECT_FALSE(loader.started());
    EXPECT_EQ(budget->reserved_host_storage_bytes(), 0u);
    expect_batch_data(loader.make_synthetic_batch(), batch_size);
    loader.begin_epoch(kl::DataLoaderSplit::Train);
    EXPECT_FALSE(loader.started());
    EXPECT_EQ(loader.pooled_host_batch_count(), 0u);
    EXPECT_THROW(loader.memory_plan(), std::logic_error);

    for (std::size_t round = 0; round < 32; ++round)
    {
        SCOPED_TRACE(round);
        const auto hits_before_train = loader.decoded_cache_hit_count();
        if (round != 0)
        {
            loader.begin_epoch(kl::DataLoaderSplit::Train);
        }
        EXPECT_EQ(loader.sample_count(), train_sample_count);
        ASSERT_EQ(loader.batch_count(), train_batch_count);

        for (std::size_t batch_index = 0; batch_index < train_batch_count; ++batch_index)
        {
            ASSERT_TRUE(loader.has_next());
            kl::Batch batch = loader.next();
            expect_batch_data(batch, batch_size);
            const auto *labels = static_cast<const std::int32_t *>(batch.targets().data());
            for (std::size_t n = 0; n < batch_size; ++n)
            {
                EXPECT_EQ(labels[n], static_cast<std::int32_t>(batch_index * batch_size + n + 1));
            }
        }
        EXPECT_FALSE(loader.has_next());
        ASSERT_TRUE(loader.started());
        EXPECT_EQ(loader.decoded_cache_image_count(), train_samples_per_epoch);
        if (round != 0)
        {
            EXPECT_EQ(loader.decoded_cache_hit_count() - hits_before_train, train_samples_per_epoch);
        }

        const auto &training_plan = loader.memory_plan();
        EXPECT_EQ(training_plan.host_prefetch_batches, 1u);
        EXPECT_EQ(budget->reserved_host_storage_bytes(), host_pool_capacity * training_plan.batch_bytes);

        loader.begin_epoch(kl::DataLoaderSplit::Validation);
        EXPECT_EQ(&loader.memory_plan(), &training_plan);
        EXPECT_EQ(loader.sample_count(), validation_sample_count);
        ASSERT_EQ(loader.batch_count(), validation_batch_count);

        std::array<std::int32_t, validation_sample_count> validation_labels;
        std::iota(validation_labels.begin(), validation_labels.end(), first_validation_label);
        std::mt19937 generator(options.seed + static_cast<std::uint32_t>(2 * round));
        std::shuffle(validation_labels.begin(), validation_labels.end(), generator);
        for (std::size_t batch_index = 0; batch_index < validation_batch_count; ++batch_index)
        {
            ASSERT_TRUE(loader.has_next());
            const kl::Batch batch = loader.next();
            const auto batch_start = batch_index * batch_size;
            const auto valid_count = std::min(batch_size, validation_sample_count - batch_start);
            expect_batch_data(batch, valid_count);
            const auto *labels = static_cast<const std::int32_t *>(batch.targets().data());
            for (std::size_t n = 0; n < valid_count; ++n)
            {
                EXPECT_EQ(labels[n], validation_labels[batch_start + n]);
            }
        }
        EXPECT_FALSE(loader.has_next());
        EXPECT_EQ(loader.decoded_cache_used_bytes(), options.decoded_cache_bytes);
        EXPECT_LE(loader.pooled_host_batch_count(), host_pool_capacity);
        EXPECT_LE(loader.host_prefetched_batch_count(), 1u);
        EXPECT_EQ(loader.pooled_device_batch_count(), 0u);

        loader.reset_epoch();
        EXPECT_EQ(loader.sample_count(), validation_sample_count);
        expect_batch_data(loader.next(), batch_size);
    }
}
