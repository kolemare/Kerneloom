#ifndef KL_CNN_NETWORK_WARM_UP_HPP
#define KL_CNN_NETWORK_WARM_UP_HPP

#include <core/synchronize.hpp>

#include <data/data_loader.hpp>

namespace kl::cnn_internal
{

    template <typename Run>
    void warm_up(DataLoader &loader, Run run)
    {
        if (loader.started() || !loader.has_next())
        {
            return;
        }

        Batch batch = loader.make_synthetic_batch();
        const Device device = batch.inputs().device();
        try
        {
            run(batch);
        }
        catch (...)
        {
            synchronize_default_stream(device);
            throw;
        }
        synchronize_default_stream(device);
    }

}

#endif // KL_CNN_NETWORK_WARM_UP_HPP
