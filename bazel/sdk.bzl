"""Expose the host SDKs used by the C++ tests and the ROCm runtime."""


def _sdk_root(ctx, variable, defaults, header):
    configured = ctx.getenv(variable)
    for directory in [configured] if configured else defaults:
        if ctx.path(directory + "/include/" + header).exists:
            return directory
    fail("Set --repo_env=%s=... to an SDK root containing include/%s" % (variable, header))


def _link_options(ctx, root, libraries):
    arch = "x86_64" if ctx.os.arch == "amd64" else ctx.os.arch
    options = []
    for suffix in ["lib/" + arch + "-linux-gnu", "lib64", "lib"]:
        directory = root + "/" + suffix
        if ctx.path(directory).exists:
            options.extend(["-L" + directory, "-Wl,-rpath," + directory])
    return options + ["-l" + library for library in libraries]


def _cudnn_impl(ctx):
    root = _sdk_root(ctx, "CUDNN_ROOT", ["/opt/cudnn", "/usr/local/cuda", "/usr"], "cudnn.h")
    for header in ctx.path(root + "/include").readdir():
        if header.basename.startswith("cudnn") and header.basename.endswith(".h"):
            ctx.symlink(header, "include/" + header.basename)
    ctx.file("BUILD.bazel", """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "cudnn",
    hdrs = glob(["include/*.h"]),
    includes = ["include"],
    linkopts = %s,
    visibility = ["//visibility:public"],
)
""" % repr(_link_options(ctx, root, ["cudnn"])))


def _rocm_impl(ctx):
    root = _sdk_root(ctx, "ROCM_PATH", ["/opt/rocm", "/usr"], "hip/hip_runtime.h")
    for directory in ["hip", "hsa", "rocm-core", "miopen", "hipblaslt", "hiprand", "rocrand", "hipblas-common"]:
        path = ctx.path(root + "/include/" + directory)
        if path.exists:
            ctx.symlink(path, "include/" + directory)
    ctx.file("BUILD.bazel", """
load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "runtime",
    hdrs = glob(["include/hip/**/*", "include/hsa/*.h", "include/rocm-core/**/*"], allow_empty = True),
    defines = ["__HIP_PLATFORM_AMD__"],
    includes = ["include"],
    linkopts = %s,
)

cc_library(
    name = "test_libraries",
    hdrs = glob(["include/miopen/**/*", "include/hipblaslt/**/*", "include/hiprand/**/*", "include/rocrand/**/*", "include/hipblas-common/**/*"], allow_empty = True),
    includes = ["include"],
    linkopts = %s,
    deps = [":runtime"],
)
""" % (
        repr(_link_options(ctx, root, ["amdhip64"])),
        repr(_link_options(ctx, root, ["hipblaslt", "MIOpen", "hiprand"])),
    ))


def _onednn_impl(ctx):
    root = _sdk_root(ctx, "ONEDNN_ROOT", ["/usr/local", "/usr"], "oneapi/dnnl/dnnl.hpp")
    ctx.symlink(ctx.path(root + "/include/oneapi/dnnl"), "include/oneapi/dnnl")
    ctx.file("BUILD.bazel", """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "dnnl",
    hdrs = glob(["include/oneapi/dnnl/*.h", "include/oneapi/dnnl/*.hpp"]),
    includes = ["include"],
    linkopts = %s,
    visibility = ["//visibility:public"],
)
""" % repr(_link_options(ctx, root, ["dnnl"])))


local_cudnn_repo = repository_rule(implementation = _cudnn_impl, local = True)

local_rocm_repo = repository_rule(implementation = _rocm_impl, local = True)

local_onednn_repo = repository_rule(implementation = _onednn_impl, local = True)
