set(KL_TEST_SUITE_OBJECTS)

add_library(kerneloom_test_support INTERFACE)
target_include_directories(kerneloom_test_support INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(kerneloom_test_support INTERFACE kerneloom_lib)

add_library(kerneloom_gpu_test_support INTERFACE)
target_link_libraries(kerneloom_gpu_test_support INTERFACE kerneloom_test_support)

function(kl_add_test_suites source_pattern test_support run_serial)
    file(GLOB suite_sources CONFIGURE_DEPENDS "${source_pattern}")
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
    set(vendor_support kerneloom_${backend}_test_support)
    file(GLOB_RECURSE vendor_sources CONFIGURE_DEPENDS
        "${suite_dir}/vendor/*.${vendor_extension}"
    )
    add_library(${vendor_support} STATIC ${vendor_sources})
    target_link_libraries(${vendor_support} PUBLIC kerneloom_test_support ${ARGN})
    target_link_libraries(kerneloom_gpu_test_support INTERFACE ${vendor_support})

    kl_add_test_suites("${suite_dir}/*_test.cpp" kerneloom_gpu_test_support TRUE)
    set(KL_TEST_SUITE_OBJECTS "${KL_TEST_SUITE_OBJECTS}" PARENT_SCOPE)
endfunction()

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
    find_package(hipblaslt CONFIG REQUIRED)
    find_package(miopen REQUIRED)
    find_package(hiprand REQUIRED)

    kl_add_backend_tests(rocm hip
        roc::hipblaslt
        MIOpen
        hiprand
    )
endif()

if(KL_ENABLE_ONEDNN)
    find_package(dnnl 3 CONFIG REQUIRED)
    add_library(kerneloom_onednn_test_support STATIC suites/cpu/vendor/onednn.cpp)
    target_link_libraries(kerneloom_onednn_test_support PUBLIC kerneloom_gpu_test_support DNNL::dnnl)
    kl_add_test_suites("suites/cpu/*_test.cpp" kerneloom_onednn_test_support TRUE)
endif()

if(NOT KL_TEST_SUITE_OBJECTS)
    message(FATAL_ERROR
        "KL_BUILD_TESTS is ON, but no test suites were found. "
        "Set KL_ENABLE_ONEDNN=ON to build the CPU oneDNN suites.")
endif()

add_executable(kerneloom_tests)
target_link_libraries(kerneloom_tests PRIVATE ${KL_TEST_SUITE_OBJECTS} GTest::gtest_main)
