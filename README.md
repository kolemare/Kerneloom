# Kerneloom
Portable C++ neural network runtime weaving CPU, CUDA, and ROCm kernels.

## Build with Bazel

Use Bazelisk or the Bazel version in `.bazelversion`. Both build systems compile the training application from `tests/manual/test_training.cpp`, which also specifies its dataset path.

| CMake workflow with Invoke | Bazel command |
| --- | --- |
| `invoke build` | `bazel build //:kerneloom` |
| `invoke build --cuda` | `bazel build --config=cuda //:kerneloom` |
| `invoke build --rocm` | `bazel build --config=rocm //:kerneloom` |
| `invoke build --cpu-tests` | `bazel build --config=onednn //tests:cpu_onednn_tests //tests:kerneloom_tests` |
| `invoke build --cuda-tests` | `bazel build --config=cuda //tests:cuda_tests //tests:kerneloom_tests` |
| `invoke build --rocm-tests` | `bazel build --config=rocm //tests:rocm_tests //tests:kerneloom_tests` |
| `invoke clean` | `bazel clean` |

Use `bazel run //:kerneloom` to launch the CPU app. Add `--config=cuda` or `--config=rocm` before the target to launch a GPU build. Build `//:kerneloom_lib` for the library alone. Add `--config=debug` for a debug build and `--jobs=32` to control build parallelism.

### Run tests

Add each suite as a `*_test.cpp` file in `tests/suites/cpu`, `tests/suites/cuda`, or `tests/suites/rocm`. CMake and Bazel discover suites from those directories. The combined test binary includes the suites enabled for that build.

```sh
invoke build --cpu-tests
invoke test --filter='*.*-*.*Benchmark*'
bazel test --config=cuda //tests:cuda_tests
bazel test --config=rocm //tests:rocm_tests
bazel test --config=cuda //tests:cuda_activation_forward_float32_test
bazel run --config=cuda //tests:kerneloom_tests -- \
  '--gtest_filter=ActivationForwardCudaFloat32.*' --gtest_repeat=5
```

The combined binary takes the same GoogleTest arguments that `invoke test` passes to the CMake binary. For a Bazel test target, pass individual GoogleTest arguments with `--test_arg`.

### CPU comparisons against oneDNN

Install oneDNN 3 with its development headers (`libdnnl-dev` on Ubuntu). Invoke enables it with `--cpu-tests`. Add `--onednn` to a CUDA or ROCm test build to include the CPU reference suites in the same executable. The `cpu_onednn_*_test.cpp` suites use the same shapes and benchmark iterations as the CUDA suites, including multi-gigabyte tensors.

```sh
invoke build --cpu-tests
invoke test --filter='*CpuOneDnnFloat32.*'
bazel test --config=onednn --test_timeout=3600 --test_output=all //tests:cpu_onednn_tests
```

For CMake directly, set `KL_BUILD_TESTS=ON` and `KL_ENABLE_ONEDNN=ON`. Point CMake at a custom installation with `CMAKE_PREFIX_PATH`, or set `--repo_env=ONEDNN_ROOT=/path/to/onednn` for Bazel. Set `OMP_NUM_THREADS` for an OpenMP oneDNN build (use `--test_env=OMP_NUM_THREADS=N` with Bazel) when comparing benchmark results.

### GPU SDK settings

- CUDA uses the local toolkit. Override its location with `--repo_env=CUDA_PATH=/path/to/cuda` and the default compute capability 7.5 with `--@rules_cuda//cuda:archs=compute_80:compute_80,sm_80`, for example. The CUDA tests also need cuDNN, which can be located with `--repo_env=CUDNN_ROOT=/path/to/cudnn`.
- ROCm uses `hipcc` on `PATH`. Set `--action_env=HIPCC=/path/to/hipcc` to choose a different compiler. Use `--action_env=HIP_ARCHS=gfx1200` to build for a specific GPU, or supply a comma-separated list. For a custom SDK install, set `ROCM_PATH` in the environment or pass its path to both `--repo_env=ROCM_PATH=...` and `--action_env=ROCM_PATH=...`. The ROCm tests require rocBLAS, MIOpen, and hipRAND.
