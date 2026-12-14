set(KL_TEST_SUITE_OBJECTS)

add_library(kerneloom_test_support INTERFACE)
target_include_directories(kerneloom_test_support INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(kerneloom_test_support INTERFACE kerneloom_lib)

add_library(kerneloom_cpu_test_support INTERFACE)
target_link_libraries(kerneloom_cpu_test_support INTERFACE kerneloom_test_support)

function(kl_add_test_suites source_pattern test_support run_serial)
    file(GLOB suite_sources CONFIGURE_DEPENDS "${source_pattern}")
    if(ARGN)
        list(FILTER suite_sources EXCLUDE REGEX "${ARGN}")
    endif()
    foreach(source IN LISTS suite_sources)
        get_filename_component(suite "${source}" NAME_WE)
        set(suite_objects ${suite}_objects)
        add_library(${suite_objects} OBJECT "${source}")
        target_link_libraries(${suite_objects} PUBLIC ${test_support} GTest::gtest)

        add_executable(${suite})
        target_link_libraries(${suite} PRIVATE ${suite_objects} GTest::gtest_main)
        add_test(NAME ${suite} COMMAND ${suite})
        if(run_serial)
            set_tests_properties(${suite} PROPERTIES RUN_SERIAL TRUE)
        endif()

        list(APPEND KL_TEST_SUITE_OBJECTS ${suite_objects})
    endforeach()
    set(KL_TEST_SUITE_OBJECTS "${KL_TEST_SUITE_OBJECTS}" PARENT_SCOPE)
endfunction()

function(kl_add_backend_tests backend vendor_extension)
    set(suite_dir "suites/${backend}")
    set(test_support kerneloom_${backend}_test_support)
    if(vendor_extension)
        file(GLOB_RECURSE vendor_sources CONFIGURE_DEPENDS
            "${suite_dir}/vendor/*.${vendor_extension}"
        )
        add_library(${test_support} STATIC ${vendor_sources})
        target_link_libraries(${test_support} PUBLIC kerneloom_test_support ${ARGN})
        # Shared tensor fixtures reference the enabled GPU's random generator.
        target_link_libraries(kerneloom_cpu_test_support INTERFACE ${test_support})
    endif()

    kl_add_test_suites("${suite_dir}/*_test.cpp" "${test_support}" TRUE)
    set(KL_TEST_SUITE_OBJECTS "${KL_TEST_SUITE_OBJECTS}" PARENT_SCOPE)
endfunction()

kl_add_test_suites("suites/cpu/*_test.cpp" kerneloom_cpu_test_support FALSE "/cpu_onednn_")

if(KL_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(CUDNN REQUIRED)

    kl_add_backend_tests(cuda cu
        CUDA::cublas
        CUDA::cudnn
        CUDA::curand
    )
endif()

if(KL_ENABLE_ROCM)
    find_package(rocblas REQUIRED)
    find_package(miopen REQUIRED)
    find_package(hiprand REQUIRED)

    kl_add_backend_tests(rocm hip
        roc::rocblas
        MIOpen
        hiprand
    )
endif()

if(KL_ENABLE_ONEDNN)
    find_package(dnnl 3 CONFIG REQUIRED)
    add_library(kerneloom_onednn_test_support STATIC suites/cpu/vendor/onednn.cpp)
    target_link_libraries(kerneloom_onednn_test_support PUBLIC kerneloom_cpu_test_support DNNL::dnnl)
    kl_add_test_suites("suites/cpu/cpu_onednn_*_test.cpp" kerneloom_onednn_test_support TRUE)
endif()

if(NOT KL_TEST_SUITE_OBJECTS)
    message(FATAL_ERROR
        "KL_BUILD_TESTS is ON, but no test suites were found. "
        "Set KL_ENABLE_ONEDNN=ON to build the CPU oneDNN suites.")
endif()

add_executable(kerneloom_tests)
target_link_libraries(kerneloom_tests PRIVATE ${KL_TEST_SUITE_OBJECTS} GTest::gtest_main)
