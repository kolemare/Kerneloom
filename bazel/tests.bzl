"""Build each GoogleTest suite once for both the individual and combined binaries."""

load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

def backend_tests(backend, support, target_compatible_with = [], exclusive = False, include = None, exclude = []):
    suites = []
    objects = []
    for src in native.glob(include or ["suites/" + backend + "/*_test.cpp"], exclude = exclude):
        suite = src.split("/")[-1][:-4]
        object_target = suite + "_objects"
        cc_library(
            name = object_target,
            srcs = [src],
            alwayslink = True,
            linkstatic = True,
            testonly = True,
            deps = [support, "@googletest//:gtest"],
            target_compatible_with = target_compatible_with,
        )
        objects.append(":" + object_target)

        cc_test(
            name = suite,
            deps = [":" + object_target, "@googletest//:gtest_main"],
            linkstatic = True,
            tags = ["exclusive"] if exclusive else [],
            target_compatible_with = target_compatible_with,
        )
        suites.append(":" + suite)

    native.test_suite(name = backend + "_tests", tests = suites)
    return objects
