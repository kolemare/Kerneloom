#include <cnn/inference/inference.hpp>
#include <cnn/network/internal/warm_up.hpp>

#include <core/synchronize.hpp>

namespace kl
{

    Inference::Inference(
        Sequential &model)
        : model_(
              model)
    {
        model_.prepareInference();
    }

    Tensor &Inference::forward(
        Batch &batch)
    {
        model_.prepareInference();
        model_.reset();

        return model_.forward(
            batch.inputs());
    }

    void Inference::run(
        DataLoader &loader,
        const std::function<
            void(
                const Tensor &prediction,
                const Tensor &targets)>
            &callback)
    {
        run_with_valid_sample_count(
            loader,
            [&callback](const Tensor &prediction, const Tensor &targets, std::size_t)
            {
                callback(prediction, targets);
            });
    }

    void Inference::run_with_valid_sample_count(
        DataLoader &loader,
        const std::function<
            void(
                const Tensor &prediction,
                const Tensor &targets,
                std::size_t valid_sample_count)>
            &callback)
    {
        cnn_internal::warm_up(loader, [this](Batch &batch)
        {
            forward(batch);
        });

        while (loader.has_next())
        {
            Batch batch =
                loader.next();

            const Device device =
                batch.inputs().device();

            try
            {
                const Tensor &prediction =
                    forward(batch);

                callback(
                    prediction,
                    batch.targets(),
                    batch.valid_sample_count());

                synchronize_default_stream(device);
            }
            catch (...)
            {
                synchronize_default_stream(device);
                throw;
            }
        }
    }

}
