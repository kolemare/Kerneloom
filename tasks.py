from invoke import task
from invoke.exceptions import Exit
from invoke.parser import ParserContext
from pathlib import Path
import shutil
import shlex


BUILD_DIR = Path("build")

APP_BINARY = BUILD_DIR / "kerneloom"
TEST_BINARY = BUILD_DIR / "tests" / "kerneloom_tests"


def remove(path):
    if path.exists():
        shutil.rmtree(path)


def cmake_build(ctx, *, cpu, cuda, rocm, app, tests, onednn, debug, jobs):
    remove(BUILD_DIR)
    args = [f"-DCMAKE_BUILD_TYPE={'Debug' if debug else 'Release'}"]
    options = {
        "KL_ENABLE_CPU": cpu,
        "KL_ENABLE_CUDA": cuda,
        "KL_ENABLE_ROCM": rocm,
        "KL_BUILD_APP": app,
        "KL_BUILD_TESTS": tests,
        "KL_ENABLE_ONEDNN": onednn,
    }
    args.extend(f"-D{name}={'ON' if enabled else 'OFF'}" for name, enabled in options.items())

    ctx.run(f"cmake -S . -B {BUILD_DIR} {' '.join(args)}", pty=True)
    command = f"cmake --build {BUILD_DIR} --parallel {jobs}"
    if app and tests:
        ctx.run(f"{command} --target kerneloom", pty=True)
    ctx.run(command, pty=True)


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
    cpu=False,
):
    """Build the combined application or one backend's application or tests."""
    selected = (cpu, cuda, rocm, cpu_tests, cuda_tests, rocm_tests)
    if sum(selected) > 1:
        raise Exit(
            "Choose one of --cpu, --cuda, --rocm, --cpu-tests, --cuda-tests, or --rocm-tests.",
            code=1,
        )

    all_backends = not any(selected)
    tests = cpu_tests or cuda_tests or rocm_tests
    include_onednn = tests and (cpu_tests or onednn)
    cmake_build(
        ctx,
        cpu=all_backends or cpu or include_onednn,
        cuda=all_backends or cuda or cuda_tests,
        rocm=all_backends or rocm or rocm_tests,
        app=not tests,
        tests=tests,
        onednn=include_onednn,
        debug=debug,
        jobs=jobs,
    )


@task
def e2e(ctx, debug=False, jobs=32):
    """Build the application and all CPU, CUDA, and ROCm test suites."""
    cmake_build(
        ctx,
        cpu=True,
        cuda=True,
        rocm=True,
        app=True,
        tests=True,
        onednn=True,
        debug=debug,
        jobs=jobs,
    )


def add_run_backend_aliases(add_arg):
    def add_arg_with_aliases(context, *args, **kwargs):
        add_arg(context, *args, **kwargs)
        if context.name == "run":
            for alias, flag in (("--0", "--cpu"), ("--1", "--cuda"), ("--2", "--rocm")):
                if flag in context.flags:
                    context.flags.alias(alias, to=flag)

    return add_arg_with_aliases


# Invoke normally treats single-character option names as short flags.
ParserContext.add_arg = add_run_backend_aliases(ParserContext.add_arg)


@task(help={
    "backend": "Device for the combined application build (cpu, cuda, rocm, or 0, 1, 2).",
    "cpu": "Run on the CPU.",
    "cuda": "Run on CUDA.",
    "rocm": "Run on ROCm.",
})
def run(ctx, backend=None, cpu=False, cuda=False, rocm=False):
    selected = [name for name, enabled in (("cpu", cpu), ("cuda", cuda), ("rocm", rocm)) if enabled]
    if len(selected) > 1 or (selected and backend is not None):
        raise Exit("Choose only one backend.", code=1)
    if selected:
        backend = selected[0]

    command = shlex.quote(str(APP_BINARY))
    if backend is not None:
        command += f" {shlex.quote(backend)}"
    ctx.run(command, pty=True)


@task(name="test")
def test(ctx, filter=None, repeat=0):
    if not TEST_BINARY.is_file():
        raise Exit(
            f"Combined test executable is missing at {TEST_BINARY}. "
            "Run invoke e2e or invoke build with --cpu-tests, --cuda-tests, or --rocm-tests.",
            code=1,
        )

    args = gtest_args(filter, repeat)
    ctx.run(f"{shlex.quote(str(TEST_BINARY))} {args}", pty=True, echo=True)
