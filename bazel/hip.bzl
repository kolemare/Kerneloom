load("@kerneloom_architectures//:settings.bzl", "ROCM_ARCH")
load("@rules_cc//cc:defs.bzl", "cc_import")

def _sanitize_label(path):
    return path.replace("/", "_").replace(".", "_").replace("-", "_")

def hip_static_library(
        name,
        srcs,
        hdrs,
        includes,
        target_compatible_with,
        testonly = False):
    object_labels = []
    include_flags = " ".join(["-I" + path for path in includes])
    default_arch = "'" + ROCM_ARCH.replace("'", "'\\''") + "'"
    compile_flags = select({
        "//bazel:debug": "-O0 -g",
        "//conditions:default": "-O3 -DNDEBUG",
    })

    for src in srcs:
        object_name = name + "_" + _sanitize_label(src) + "_object"
        object_file = object_name + ".o"

        native.genrule(
            name = object_name,
            srcs = [src] + hdrs,
            outs = [object_file],
            cmd = ("""
                archs=%s
                archs="$${HIP_ARCHS:-$$archs}"
                arch_flags=()
                for arch in $${archs//,/ }; do
                    arch_flags+=("--offload-arch=$$arch")
                done
                "$${HIPCC:-hipcc}" -std=c++20 -fPIC -DKL_ENABLE_ROCM "$${arch_flags[@]}" %s -c $(location %s) -o $@
            """ % (default_arch, include_flags, src)).strip() + " " + compile_flags,
            tags = ["manual"],
        )

        object_labels.append(":" + object_name)

    archive_name = name + "_archive"

    native.genrule(
        name = archive_name,
        srcs = object_labels,
        outs = ["lib%s.a" % name],
        cmd = "ar rcs $@ $(SRCS)",
        tags = ["manual"],
    )

    cc_import(
        name = name,
        hdrs = hdrs,
        static_library = ":" + archive_name,
        target_compatible_with = target_compatible_with,
        testonly = testonly,
    )
