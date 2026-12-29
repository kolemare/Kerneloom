#ifndef KL_TRAINING_HPP
#define KL_TRAINING_HPP

#include <cnn/losses/loss.hpp>
#include <cnn/network/sequential.hpp>
#include <cnn/optimizers/optimizer.hpp>
#include <cnn/optimizers/parameter.hpp>
#include <cnn/training/training_progress.hpp>
#include <cnn/training/training_result.hpp>

#include <core/tensor_pool.hpp>

#include <data/batch.hpp>
#include <data/data_loader.hpp>

#include <cstddef>
#include <vector>

namespace kl
{

    class Training
    {
    public:
        Training(
            Sequential &model,
            Loss &loss,
            Optimizer &optimizer);

        TrainingResult trainBatch(
            Batch &batch);

        TrainingEpochResult trainEpoch(
            DataLoader &loader,
            std::size_t epoch,
            std::size_t epoch_count,
            const TrainingCallback &callback = {});

        // Evaluates the validation split after each epoch when the loader has one.
        std::vector<TrainingEpochResult> fit(
            DataLoader &loader,
            std::size_t epoch_count,
            const TrainingCallback &callback = {});

        std::vector<TrainingEpochResult> fit(
            DataLoader &train_loader,
            DataLoader &validation_loader,
            std::size_t epoch_count,
            const TrainingCallback &callback = {});

    private:
        Tensor &forward_batch(Batch &batch, bool update_running_statistics = true);

        void backward_batch();

        Sequential &model_;
        Loss &loss_;
        Optimizer &optimizer_;

        std::vector<Parameter> parameters_;

        TensorPool loss_pool_;
    };

}

#endif // KL_TRAINING_HPP
