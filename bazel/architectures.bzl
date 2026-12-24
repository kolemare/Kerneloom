"""Expose the shared GPU architecture settings to Bazel."""

def _gpu_architectures_impl(ctx):
    architectures = json.decode(ctx.read(ctx.attr.config))
    cuda_archs = ["compute_{0},sm_{0}".format(architectures["cuda"])]

    ctx.file("BUILD.bazel", """
config_setting(
    name = "default_cuda_archs",
    flag_values = {"@rules_cuda//cuda:archs": ""},
    visibility = ["//visibility:public"],
)
""")
    ctx.file("settings.bzl", """
CUDA_ARCHS = select({
    Label("//:default_cuda_archs"): %s,
    "//conditions:default": [],
})
ROCM_ARCH = %s
""" % (repr(cuda_archs), repr(architectures["rocm"])))

gpu_architectures = repository_rule(
    implementation = _gpu_architectures_impl,
    attrs = {"config": attr.label(allow_single_file = True, mandatory = True)},
)
