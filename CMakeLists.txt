cmake_minimum_required(VERSION 3.21)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" NABLANET_VERSION)
string(STRIP "${NABLANET_VERSION}" NABLANET_VERSION)
project(NablaNet VERSION ${NABLANET_VERSION} LANGUAGES CXX)

# The contributor checks must actually use the requested compiler family.
if(DEFINED NABLANET_EXPECT_COMPILER AND
   NOT CMAKE_CXX_COMPILER_ID STREQUAL NABLANET_EXPECT_COMPILER AND
   NOT (NABLANET_EXPECT_COMPILER STREQUAL "Clang" AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"))
    message(FATAL_ERROR "Expected ${NABLANET_EXPECT_COMPILER}, got ${CMAKE_CXX_COMPILER_ID} at ${CMAKE_CXX_COMPILER}")
endif()

include(GNUInstallDirs)
include(CTest)
include(CMakePackageConfigHelpers)

set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)

option(NABLANET_BUILD_EXAMPLES "Build NablaNet usage examples" OFF)

set(NABLANET_CORE_SOURCES
    src/common.cpp
    src/datasets.cpp
    src/equations.cpp
    src/evaluation.cpp
    src/noise.cpp
    src/execution.cpp
    src/gradient_transforms.cpp
    src/mlp.cpp
    src/norms.cpp
    src/objective_functions.cpp
    src/optimizers.cpp
    src/parameters.cpp
    src/problem.cpp
    src/groups.cpp
    src/train.cpp
    src/wolfe_analysis.cpp
)

add_library(NablaNet STATIC ${NABLANET_CORE_SOURCES})
target_include_directories(NablaNet PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
include(cmake/EmbedTables.cmake)
add_library(NablaNet::NablaNet ALIAS NablaNet)
target_link_libraries(NablaNet PUBLIC Threads::Threads)

target_compile_features(NablaNet PUBLIC cxx_std_20)
set_target_properties(NablaNet PROPERTIES CXX_EXTENSIONS OFF)

target_include_directories(NablaNet
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(MSVC)
    target_compile_options(NablaNet PRIVATE /W4 /permissive-)
else()
    target_compile_options(NablaNet PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(NABLANET_BUILD_EXAMPLES)
    add_executable(nablanet_example examples/nablanet_library_example.cpp)
    target_link_libraries(nablanet_example PRIVATE NablaNet::NablaNet)

    add_executable(nablanet_parameters examples/parameters.cpp)
    target_link_libraries(nablanet_parameters PRIVATE NablaNet::NablaNet)

    add_executable(nablanet_problem examples/problem.cpp)
    target_link_libraries(nablanet_problem PRIVATE NablaNet::NablaNet)

    add_executable(nablanet_groups examples/groups.cpp)
    target_link_libraries(nablanet_groups PRIVATE NablaNet::NablaNet)

    foreach(example IN ITEMS power_plant letter_recognition heat_equation equations)
        add_executable(nablanet_${example} examples/${example}.cpp)
        target_link_libraries(nablanet_${example} PRIVATE NablaNet::NablaNet)
    endforeach()

    add_executable(nablanet_concurrency_benchmark examples/concurrency_benchmark.cpp)
    target_link_libraries(nablanet_concurrency_benchmark PRIVATE NablaNet::NablaNet)
endif()

if(BUILD_TESTING)
    function(add_nablanet_test test_name source label)
        add_executable(${test_name} ${source})
        target_link_libraries(${test_name} PRIVATE NablaNet::NablaNet)
        add_test(NAME ${test_name} COMMAND ${test_name})
        set_tests_properties(${test_name} PROPERTIES LABELS "${label}")
        if(MINGW)
            get_filename_component(NABLANET_COMPILER_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
            set_tests_properties(${test_name} PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${NABLANET_COMPILER_BIN}"
            )
        endif()
    endfunction()

    add_nablanet_test(nablanet_test_parameters tests/test_parameters.cpp Numerics)
    add_nablanet_test(nablanet_test_problem tests/test_problem.cpp Optimizers)
    add_nablanet_test(nablanet_test_groups tests/test_groups.cpp Optimizers)
    add_nablanet_test(nablanet_test_datasets tests/test_datasets.cpp Datasets)
    add_nablanet_test(nablanet_test_equations tests/test_equations.cpp Numerics)
    add_nablanet_test(nablanet_test_numerics tests/test_numerics.cpp Numerics)
    add_nablanet_test(nablanet_test_validation tests/test_validation.cpp Numerics)
    add_nablanet_test(nablanet_test_norms tests/test_norms.cpp Numerics)
    add_nablanet_test(nablanet_test_initializers tests/test_initializers.cpp Initialization)
    add_nablanet_test(nablanet_test_activations tests/test_activations.cpp Activations)
    add_nablanet_test(nablanet_test_parallel tests/test_parallel.cpp Parallel)
    set_tests_properties(nablanet_test_parallel PROPERTIES TIMEOUT 60)
    add_nablanet_test(nablanet_test_adamw tests/test_adamw.cpp Optimizers)
    add_nablanet_test(nablanet_test_optimizer_contract tests/test_optimizer_contract.cpp Optimizers)
    add_nablanet_test(nablanet_test_optimizer_schedules tests/test_optimizer_schedules.cpp Optimizers)
    add_nablanet_test(nablanet_test_gradient_transforms tests/test_gradient_transforms.cpp Optimizers)
    add_nablanet_test(nablanet_test_optimizer_pipeline tests/test_optimizer_pipeline.cpp Optimizers)
    add_nablanet_test(nablanet_test_training_observer tests/test_training_observer.cpp Training)
    add_nablanet_test(nablanet_test_evaluation tests/test_evaluation.cpp Evaluation)
    add_nablanet_test(nablanet_test_cadamw tests/test_cadamw.cpp Optimizers)
    add_nablanet_test(nablanet_test_proximal tests/test_proximal.cpp Regularization)
    add_nablanet_test(nablanet_test_regularization tests/test_regularization.cpp Regularization)
    add_nablanet_test(nablanet_test_autodiff tests/test_autodiff.cpp Autodiff)
    add_nablanet_test(nablanet_test_objective_hvps tests/test_objective_hvps.cpp Objectives)
    add_nablanet_test(nablanet_test_classification_objectives tests/test_classification_objectives.cpp Objectives)
    add_nablanet_test(nablanet_test_newton_cg tests/test_newton_cg.cpp Optimizers)
    add_nablanet_test(nablanet_test_lbfgs tests/test_lbfgs.cpp Optimizers)
    add_nablanet_test(nablanet_test_regression tests/test_regression.cpp Regression)
endif()

install(TARGETS NablaNet
    EXPORT NablaNetTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY include/nablanet
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.hpp"
)

install(FILES LICENSE.txt DATASET_CREDITS.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/NablaNet
)

install(FILES data/NOTICE.txt data/manifest.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/NablaNet/data
)

install(EXPORT NablaNetTargets
    FILE NablaNetTargets.cmake
    NAMESPACE NablaNet::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NablaNet
)

configure_package_config_file(
    cmake/NablaNetConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/NablaNetConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NablaNet
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/NablaNetConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/NablaNetConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/NablaNetConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NablaNet
)
