#include <cnn/training/training.hpp>

#include <cnn/evaluation/evaluation.hpp>
#include <cnn/evaluation/evaluation_result.hpp>
#include <cnn/metrics/classification_metrics.hpp>
#include <cnn/network/internal/warm_up.hpp>

#include <core/device.hpp>
#include <core/dtype.hpp>
#include <core/tensor.hpp>

#include <stdexcept>
#include <vector>

namespace kl
{

    namespace
    {

        void dispatch_epoch_callback(
            const TrainingCallback &callback,
            std::size_t epoch,
            std::size_t epoch_count,
            std::size_t batch_index,
            std::size_t batch_count,
            float batch_loss,
            float average_loss,
            float batch_accuracy,
            float average_accuracy,
            bool epoch_complete)
        {
            if (!callback)
            {
                return;
            }

            callback(
                TrainingProgress{
                    epoch,
                    epoch_count,
                    batch_index,
                    batch_count,
                    batch_loss,
                    average_loss,
                    batch_accuracy,
                    average_accuracy,
                    0.0f,
                    0.0f,
                    false,
                    epoch_complete});
        }

        void dispatch_validation_callback(
            const TrainingCallback &callback,
            std::size_t epoch,
            std::size_t epoch_count,
            std::size_t batch_index,
            std::size_t batch_count,
            const TrainingEpochResult &result)
        {
            if (!callback)
            {
                return;
            }

            callback(
                TrainingProgress{
                    epoch,
                    epoch_count,
                    batch_index,
                    batch_count,
                    result.average_loss,
                    result.average_loss,
                    result.accuracy,
                    result.accuracy,
                    result.validation_loss,
                    result.validation_accuracy,
                    true,
                    true});
        }

    }

    Training::Training(
        Sequential &model,
        Loss &loss,
        Optimizer &optimizer)
        : model_(
              model),
          loss_(
              loss),
          optimizer_(
              optimizer)
    {
        model_.prepareTraining();

        model_.collectParameters(
            parameters_);

        optimizer_.prepare(
            parameters_);
    }

    Tensor &Training::forward_batch(Batch &batch, bool update_running_statistics)
    {
        model_.setMode(
            LayerMode::Training);

        model_.reset();
        loss_pool_.reset();

        return model_.forward(batch.inputs(),
                              {.valid_sample_count = batch.valid_sample_count(),
                               .update_running_statistics = update_running_statistics});
    }

    void Training::backward_batch()
    {
        model_.backward(loss_.backward(loss_pool_));
    }

    TrainingResult Training::trainBatch(
        Batch &batch)
    {
        Tensor &prediction = forward_batch(batch);

        Tensor &loss_value =
            loss_.forward(
                prediction,
                batch.targets(),
                loss_pool_,
                batch.valid_sample_count());

        const std::size_t correct_sample_count =
            count_correct_predictions(
                prediction,
                batch.targets(),
                batch.valid_sample_count());

        const float accuracy =
            static_cast<float>(
                correct_sample_count) /
            static_cast<float>(
                batch.valid_sample_count());

        backward_batch();

        optimizer_.step(
            parameters_);

        Tensor loss_cpu =
            loss_value.to(
                Device::cpu());

        if (loss_cpu.dtype() !=
                DType::Float32 ||
            loss_cpu.numel() !=
                1)
        {
            throw std::runtime_error(
                "Training expects scalar Float32 loss");
        }

        const float *loss_data =
            static_cast<const float *>(
                loss_cpu.data());

        return TrainingResult{
            loss_data[0],
            accuracy,
            batch.valid_sample_count(),
            correct_sample_count};
    }

    TrainingEpochResult Training::trainEpoch(
        DataLoader &loader,
        std::size_t epoch,
        std::size_t epoch_count,
        const TrainingCallback &callback)
    {
        cnn_internal::warm_up(loader, [this](Batch &batch)
        {
            Tensor &prediction = forward_batch(batch, false);
            loss_.forward(prediction, batch.targets(), loss_pool_, batch.valid_sample_count());
            backward_batch();
        });

        float total_weighted_loss =
            0.0f;

        std::size_t batch_index =
            0;

        std::size_t total_sample_count =
            0;

        std::size_t total_correct_sample_count =
            0;

        const std::size_t batch_count =
            loader.batch_count();

        while (loader.has_next())
        {
            Batch batch =
                loader.next();

            const TrainingResult result =
                trainBatch(
                    batch);

            ++batch_index;

            total_weighted_loss +=
                result.loss *
                static_cast<float>(
                    result.sample_count);

            total_sample_count +=
                result.sample_count;

            total_correct_sample_count +=
                result.correct_sample_count;

            const float average_loss =
                total_weighted_loss /
                static_cast<float>(
                    total_sample_count);

            const float average_accuracy =
                static_cast<float>(
                    total_correct_sample_count) /
                static_cast<float>(
                    total_sample_count);

            dispatch_epoch_callback(
                callback,
                epoch,
                epoch_count,
                batch_index,
                batch_count,
                result.loss,
                average_loss,
                result.accuracy,
                average_accuracy,
                false);
        }

        if (batch_index == 0)
        {
            throw std::runtime_error(
                "Training::trainEpoch received no batches");
        }

        if (total_sample_count == 0)
        {
            throw std::runtime_error(
                "Training::trainEpoch received no valid samples");
        }

        const TrainingEpochResult result{
            total_weighted_loss /
                static_cast<float>(
                    total_sample_count),
            static_cast<float>(
                total_correct_sample_count) /
                static_cast<float>(
                    total_sample_count),
            0.0f,
            0.0f,
            false,
            batch_index,
            total_sample_count,
            total_correct_sample_count,
            0,
            0,
            0};

        dispatch_epoch_callback(
            callback,
            epoch,
            epoch_count,
            batch_index,
            batch_count,
            result.average_loss,
            result.average_loss,
            result.accuracy,
            result.accuracy,
            true);

        return result;
    }

    std::vector<TrainingEpochResult>
    Training::fit(
        DataLoader &loader,
        std::size_t epoch_count,
        const TrainingCallback &callback)
    {
        if (loader.has_validation_split())
        {
            return fit(loader, loader, epoch_count, callback);
        }

        if (epoch_count == 0)
        {
            throw std::runtime_error(
                "Training::fit epoch count must be greater than zero");
        }

        std::vector<TrainingEpochResult>
            results;

        results.reserve(
            epoch_count);

        for (std::size_t epoch = 1;
             epoch <= epoch_count;
             ++epoch)
        {
            if (epoch > 1)
            {
                loader.reset_epoch();
            }

            results.push_back(
                trainEpoch(
                    loader,
                    epoch,
                    epoch_count,
                    callback));
        }

        return results;
    }

    std::vector<TrainingEpochResult>
    Training::fit(
        DataLoader &train_loader,
        DataLoader &validation_loader,
        std::size_t epoch_count,
        const TrainingCallback &callback)
    {
        if (epoch_count == 0)
        {
            throw std::runtime_error(
                "Training::fit epoch count must be greater than zero");
        }

        const bool shared_loader = &train_loader == &validation_loader;
        if (shared_loader && !train_loader.has_validation_split())
        {
            throw std::invalid_argument("Training::fit requires a validation split on the shared loader");
        }

        std::vector<TrainingEpochResult>
            results;

        results.reserve(
            epoch_count);

        Evaluation evaluation(
            model_,
            loss_);

        for (std::size_t epoch = 1;
             epoch <= epoch_count;
             ++epoch)
        {
            if (shared_loader)
            {
                train_loader.begin_epoch(DataLoaderSplit::Train);
            }
            else if (epoch > 1)
            {
                train_loader.reset_epoch();
            }

            TrainingEpochResult result =
                trainEpoch(
                    train_loader,
                    epoch,
                    epoch_count,
                    callback);

            if (shared_loader)
            {
                validation_loader.begin_epoch(DataLoaderSplit::Validation);
            }
            else
            {
                validation_loader.reset_epoch();
            }

            const EvaluationResult validation_result =
                evaluation.evaluate(
                    validation_loader, loss_pool_);

            result.validation_loss =
                validation_result.average_loss;

            result.validation_accuracy =
                validation_result.accuracy;

            result.has_validation =
                true;

            result.validation_batch_count =
                validation_result.batch_count;

            result.validation_sample_count =
                validation_result.sample_count;

            result.validation_correct_sample_count =
                validation_result.correct_sample_count;

            dispatch_validation_callback(
                callback,
                epoch,
                epoch_count,
                result.batch_count,
                result.batch_count,
                result);

            results.push_back(
                result);
        }

        return results;
    }

}
