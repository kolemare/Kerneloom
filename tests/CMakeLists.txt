set(KL_TEST_SUITE_OBJECTS)

function(kl_add_backend_tests backend vendor_extension)
    file(GLOB_RECURSE vendor_sources CONFIGURE_DEPENDS
        "vendor/${backend}/*.${vendor_extension}"
    )

    set(test_support kerneloom_${backend}_test_support)
    add_library(${test_support} STATIC ${vendor_sources})
    target_include_directories(${test_support} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${test_support} PUBLIC kerneloom_lib ${ARGN})

    file(GLOB_RECURSE suite_sources CONFIGURE_DEPENDS
        "suites/${backend}_*.cpp"
    )
    foreach(source IN LISTS suite_sources)
        get_filename_component(suite "${source}" NAME_WE)
        set(suite_objects ${suite}_objects)
        add_library(${suite_objects} OBJECT "${source}")
        target_link_libraries(${suite_objects} PUBLIC ${test_support} GTest::gtest_main)

        add_executable(${suite})
        target_link_libraries(${suite} PRIVATE ${suite_objects})
        add_test(NAME ${suite} COMMAND ${suite})

        list(APPEND KL_TEST_SUITE_OBJECTS ${suite_objects})
    endforeach()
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
    find_package(rocblas REQUIRED)
    find_package(miopen REQUIRED)
    find_package(hiprand REQUIRED)

    kl_add_backend_tests(rocm hip
        roc::rocblas
        MIOpen
        hiprand
    )
endif()

if(KL_TEST_SUITE_OBJECTS)
    add_executable(kerneloom_tests)
    target_link_libraries(kerneloom_tests PRIVATE ${KL_TEST_SUITE_OBJECTS})
endif()
