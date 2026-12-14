from invoke import task
from invoke.exceptions import Exit
from pathlib import Path
import shutil
import shlex


BUILD_DIR = Path("build")

APP_BINARY = BUILD_DIR / "kerneloom"
TEST_BINARY = BUILD_DIR / "tests" / "kerneloom_tests"


def remove(path):
    if path.exists():
        shutil.rmtree(path)


def cmake_build(ctx, build_dir, cuda=False, rocm=False, debug=False, tests=False, jobs=16, onednn=False):
    if cuda and rocm:
        raise ValueError("choose only one backend: --cuda or --rocm")

    args = [f"-DCMAKE_BUILD_TYPE={'Debug' if debug else 'Release'}"]

    if cuda:
        args.append("-DKL_ENABLE_CUDA=ON")
    elif rocm:
        args.append("-DKL_ENABLE_ROCM=ON")

    if tests:
        args += ["-DKL_BUILD_TESTS=ON", "-DKL_BUILD_APP=OFF"]
        if onednn:
            args.append("-DKL_ENABLE_ONEDNN=ON")

    ctx.run(f"cmake -S . -B {build_dir} {' '.join(args)}", pty=True)
    ctx.run(f"cmake --build {build_dir} -j {jobs}", pty=True)


def test_filter(name):
    if not name:
        return None

    if "." not in name:
        return f"{name}.*"

    return name


def gtest_args(filter=None, repeat=0):
    args = []

    selected_filter = test_filter(filter)

    if selected_filter:
        args.append(f"--gtest_filter={shlex.quote(selected_filter)}")

    if repeat:
        args.append(f"--gtest_repeat={repeat}")

    return " ".join(args)


@task
def clean(ctx):
    remove(BUILD_DIR)


@task
def build(
    ctx,
    cuda=False,
    rocm=False,
    cpu_tests=False,
    cuda_tests=False,
    rocm_tests=False,
    debug=False,
    jobs=32,
    onednn=False,
):
    test_backends = (cpu_tests, cuda_tests, rocm_tests)
    if sum(test_backends) > 1:
        raise Exit("Choose one of --cpu-tests, --cuda-tests, or --rocm-tests.", code=1)

    tests = any(test_backends)
    remove(BUILD_DIR)
    cmake_build(
        ctx,
        BUILD_DIR,
        cuda=cuda_tests if tests else cuda,
        rocm=rocm_tests if tests else rocm,
        debug=debug,
        tests=tests,
        jobs=jobs,
        onednn=cpu_tests or onednn,
    )


@task
def run(ctx):
    ctx.run(str(APP_BINARY), pty=True)


@task(name="test")
def test(ctx, filter=None, repeat=0):
    if not TEST_BINARY.is_file():
        raise Exit(
            f"Combined test executable is missing at {TEST_BINARY}. "
            "Run invoke build with --cpu-tests, --cuda-tests, or --rocm-tests.",
            code=1,
        )

    args = gtest_args(filter, repeat)
    ctx.run(f"{shlex.quote(str(TEST_BINARY))} {args}", pty=True, echo=True)
