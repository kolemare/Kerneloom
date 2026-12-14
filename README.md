# Kerneloom

Portable C++ neural network runtime weaving CPU, CUDA, and ROCm kernels.

## Requirements

Use a C++20 toolchain. CMake builds require CMake 3.21 or newer. Install Python Invoke to use the `invoke` commands. For Bazel, use Bazelisk or the version in [`.bazelversion`](.bazelversion).

| Backend | Build dependency | Test dependencies |
| --- | --- | --- |
| CPU | C++20 toolchain | oneDNN 3 development package (`libdnnl-dev` on Ubuntu) |
| CUDA | CUDA Toolkit | cuDNN and the CUDA Toolkit's cuBLAS and cuRAND |
| ROCm | ROCm HIP SDK | rocBLAS, MIOpen, and hipRAND |

Run the commands from the repository root with one backend per build. The CMake GPU examples use CUDA architecture `120` and ROCm architecture `gfx1200`. Adjust these values for your GPU.

## Build and run the training application

Set the dataset path in [`tests/manual/test_training.cpp`](tests/manual/test_training.cpp#L34) before running the example.

| Backend | Build with Invoke | Build with Bazel | Run with Bazel |
| --- | --- | --- | --- |
| CPU | `invoke build` | `bazel build //:kerneloom` | `bazel run //:kerneloom` |
| CUDA | `invoke build --cuda` | `bazel build --config=cuda //:kerneloom` | `bazel run --config=cuda //:kerneloom` |
| ROCm | `invoke build --rocm` | `bazel build --config=rocm //:kerneloom` | `bazel run --config=rocm //:kerneloom` |

Run `invoke run` after building the application with Invoke. Each `invoke build` replaces the shared `build/` directory.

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

## Build and run tests

| Backend | Build with Invoke | Build and run with Bazel |
| --- | --- | --- |
| CPU | `invoke build --cpu-tests` | `bazel test --config=cpu //tests:cpu_tests` |
| CUDA | `invoke build --cuda-tests` | `bazel test --config=cuda //tests:cuda_tests` |
| ROCm | `invoke build --rocm-tests` | `bazel test --config=rocm //tests:rocm_tests` |

Run `invoke test` after building tests with Invoke. It runs the combined GoogleTest executable for the selected build. CPU test builds enable oneDNN. Add `--onednn` to an Invoke GPU test build, or `--config=onednn` to a Bazel GPU build of `//tests:kerneloom_tests`, to include the CPU reference suites in the combined executable.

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
