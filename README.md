# Kerneloom

Portable C++ neural network runtime weaving CPU, CUDA, and ROCm kernels.

## Requirements

Use a C++20 toolchain. CMake builds require CMake 3.21 or newer. Install Python Invoke to use the `invoke` commands. For Bazel, use Bazelisk or the version in [`.bazelversion`](.bazelversion).

| Backend | Build dependency | Test dependencies |
| --- | --- | --- |
| CPU | C++20 toolchain | oneDNN 3 development package (`libdnnl-dev` on Ubuntu) |
| CUDA | CUDA Toolkit | cuDNN and the CUDA Toolkit's cuBLAS and cuRAND |
| ROCm | ROCm HIP SDK | hipBLASLt, MIOpen, and hipRAND |

On Ubuntu 26.04, install the hipBLASLt development package with `sudo apt install libhipblaslt-dev`. If hipBLASLt is installed in a separate SDK, set `hipblaslt_DIR` to the directory containing `hipblaslt-config.cmake` before running the CMake or Invoke build.

Run the commands from the repository root. The CMake GPU examples use CUDA architecture `120` and ROCm architecture `gfx1200`. Adjust these values for your GPU.

## Build and run the training application

Set the dataset path in [`tests/manual/test_training.cpp`](tests/manual/test_training.cpp#L34) before running the example.

| Backend | Build with Invoke | Build with Bazel | Run with Bazel |
| --- | --- | --- | --- |
| CPU, CUDA, and ROCm | `invoke build` | `bazel build //:kerneloom` | `bazel run //:kerneloom -- cpu` |
| CPU | `invoke build --cpu` | `bazel build --config=cpu //:kerneloom` | `bazel run --config=cpu //:kerneloom` |
| CUDA | `invoke build --cuda` | `bazel build --config=cuda //:kerneloom` | `bazel run --config=cuda //:kerneloom` |
| ROCm | `invoke build --rocm` | `bazel build --config=rocm //:kerneloom` | `bazel run --config=rocm //:kerneloom` |

For a combined build, pass `cpu`, `cuda`, or `rocm` after `--` with `bazel run`, or use `invoke run --cpu`, `invoke run --cuda`, or `invoke run --rocm`. The numeric selectors `0`, `1`, and `2` also work. Backend-specific builds use their configured backend. Each `invoke build` replaces the shared `build/` directory.

### CMake directly

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --parallel 32

cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release \
  -DKL_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/cuda --parallel 32

cmake -S . -B build/rocm -DCMAKE_BUILD_TYPE=Release \
  -DKL_ENABLE_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1200
cmake --build build/rocm --parallel 32
```

Run `./build/cpu/kerneloom`, `./build/cuda/kerneloom`, or `./build/rocm/kerneloom` for the selected backend. To build the library by itself, use the CMake target `kerneloom_lib` or the Bazel target `//:kerneloom_lib` with the same backend configuration.

For a debug build, use `invoke build --debug`, `-DCMAKE_BUILD_TYPE=Debug` with CMake, or `--config=debug` with Bazel. Add the backend flags for the configuration you want. Use `invoke clean` to remove its build directory or `bazel clean` to clean Bazel outputs.

## DataLoader usage

### Training and validation

Use one loader for both splits. `Training::fit(loader, epochs)` trains and then validates each epoch, reusing the workers, batch buffers, and memory budget.

```cpp
auto split = kl::split_dataset(dataset.samples(), 0.8f, 0.2f);
kl::DataLoader loader(
    std::move(split.train),
    std::move(split.validation),
    kl::ImageTransform(32, 32),
    device);
```

Configure the model with `loader.batch_size()` and match its input dimensions, dtype, and device to the loader. See the complete [training example](tests/manual/test_training.cpp).

Let `Training::fit` or `Inference::run` start a fresh loader so the model warms up before prefetch begins. For manual iteration, `next()` starts prefetch on demand and `start()` starts it explicitly. Select a split with `begin_epoch(split)`. Use `reset_epoch()` to restart the current split.

### Batch lifetime and GPU streams

- Use one consumer thread per loader for iteration and split changes. The loader manages its prefetch workers internally.
- Release batches as you go and before changing splits. Each `Batch` copy retains its storage. If you hold every slot, another call to `next()` can wait indefinitely.
- `Inference::run` waits for the default GPU stream after each callback. If a callback uses another stream, ensure the prediction is ready before reading it and finish that stream's work before returning. When calling `Inference::forward` directly, keep the batch alive until GPU work has finished and complete any use of the prediction before the next forward pass.
- A GPU error can interrupt synchronization. Resolve the device error before reusing the loader.

### Memory budgeting

- For multiple loaders on the same device, pass the same `std::shared_ptr<DataLoaderMemoryBudget>` to each loader and set `expected_loader_count` to the number of loaders. The first default loader can reserve most of the allowance and leave too little for another. See the [ten-loader example](tests/manual/test_dataloader_memory_budget.cpp).
- For automatic planning, cap `MemoryPolicy::max_host_prefetch_batches` and `MemoryPolicy::max_device_prefetch_batches`. Set the caps in `options.memory` for a default budget or in the policy passed to an explicit budget. Use `loader.memory_plan()` after startup to inspect the reservation.
- Allow RAM for decoding at the source image resolution, even when the transform produces small tensors. With large images or limited RAM, lower `DataLoaderOptions::loader_workers` to reduce the number of simultaneous decodes.

## Build and run tests

| Backend | Build with Invoke | Build and run with Bazel |
| --- | --- | --- |
| CPU | `invoke build --cpu-tests` | `bazel test --config=cpu //tests:cpu_tests` |
| CUDA | `invoke build --cuda-tests` | `bazel test --config=cuda //tests:cuda_tests` |
| ROCm | `invoke build --rocm-tests` | `bazel test --config=rocm //tests:rocm_tests` |

Use `invoke e2e` or `bazel build --config=e2e //tests:e2e` to build the application, the combined test runner, and every individual suite. Run all three backends' suites with `bazel test --config=e2e //tests:kerneloom_tests`.

Run `invoke test` after building tests with Invoke. It runs the combined GoogleTest executable for the selected build. CPU test builds enable oneDNN. Add `--onednn` to an Invoke GPU test build, or `--config=onednn` to a Bazel GPU build of `//tests:kerneloom_tests`, to include the CPU reference suites in the combined executable.

The ROCm Float32 linear tests use hipBLASLt for their reference results and benchmarks. The forward bias is fused into matmul, and the bias-gradient reference sums over the batch with a one-column matmul.

### CMake directly

```sh
cmake -S . -B build_tests/cpu -DCMAKE_BUILD_TYPE=Release \
  -DKL_BUILD_APP=OFF -DKL_BUILD_TESTS=ON -DKL_ENABLE_ONEDNN=ON
cmake --build build_tests/cpu --parallel 32
ctest --test-dir build_tests/cpu --output-on-failure

cmake -S . -B build_tests/cuda -DCMAKE_BUILD_TYPE=Release \
  -DKL_BUILD_APP=OFF -DKL_BUILD_TESTS=ON \
  -DKL_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCUDNN_ROOT=/opt/cudnn
cmake --build build_tests/cuda --parallel 32
ctest --test-dir build_tests/cuda --output-on-failure

cmake -S . -B build_tests/rocm -DCMAKE_BUILD_TYPE=Release \
  -DKL_BUILD_APP=OFF -DKL_BUILD_TESTS=ON \
  -DKL_ENABLE_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1200
cmake --build build_tests/rocm --parallel 32
ctest --test-dir build_tests/rocm --output-on-failure
```

Each CMake test build also produces `tests/kerneloom_tests` in its build directory. Add `-DKL_ENABLE_ONEDNN=ON` to a GPU test configuration to include the CPU reference suites.

### Filter tests and view benchmark output

The full suites run correctness checks and benchmarks, including cases with multi-gigabyte tensors. To run only correctness cases, use the same GoogleTest filter with each entry point. These examples use CPU.

```sh
invoke test --filter='*.*-*.*Benchmark*'
./build_tests/cpu/tests/kerneloom_tests '--gtest_filter=*.*-*.*Benchmark*'
bazel test --config=cpu //tests:cpu_tests \
  '--test_arg=--gtest_filter=*.*-*.*Benchmark*'
```

Add `--verbose` to your CTest command or `--test_output=all` to your Bazel command to see timings from passing tests. For OpenMP oneDNN benchmarks, set `OMP_NUM_THREADS` in the shell or pass it to Bazel with `--test_env=OMP_NUM_THREADS=N`.

CMake and Bazel discover individual suites in `tests/suites/{cpu,cuda,rocm}`. Use the `*_test.cpp` filename without the extension for the CTest name or Bazel target name. For example, `bazel test --config=cpu //tests:cpu_activation_forward_float32_test` runs the CPU activation forward suite.
