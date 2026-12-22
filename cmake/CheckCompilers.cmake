# cmake -P cmake/CheckCompilers.cmake
# Add -DRUN_TESTS=OFF before -P to compile and link without running tests.
cmake_minimum_required(VERSION 3.21)

get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
option(RUN_TESTS "Run the test suite and installed consumer after building" ON)
set(compilers gcc clang)
if(DEFINED ONLY)
    if(NOT ONLY MATCHES "^(gcc|clang|msvc)$")
        message(FATAL_ERROR "ONLY must be gcc, clang or msvc")
    endif()
    set(compilers "${ONLY}")
elseif(WIN32)
    list(APPEND compilers msvc)
endif()

function(build_and_test directory config)
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${directory}" --config "${config}"
        COMMAND_ERROR_IS_FATAL ANY)
    if(RUN_TESTS)
        execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${directory}" -C "${config}"
            --output-on-failure --no-tests=error COMMAND_ERROR_IS_FATAL ANY)
    endif()
endfunction()

function(check_toolchain name family config toolchain)
    message(STATUS "Checking ${name} (${config}) with ${toolchain}, RUN_TESTS=${RUN_TESTS}")
    # Keep each compiler path or Visual Studio generator in a separate cache.
    string(SHA256 key "${toolchain}")
    string(SUBSTRING "${key}" 0 10 key)
    set(build "${root}/build/compilers/${name}-${key}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${root}" -B "${build}" ${ARGN}
        "-DNABLANET_EXPECT_COMPILER=${family}" -DBUILD_TESTING=ON -DNABLANET_BUILD_EXAMPLES=ON
        -DCMAKE_INSTALL_LIBDIR=lib COMMAND_ERROR_IS_FATAL ANY)
    build_and_test("${build}" "${config}")

    # Exercise the installed headers and exported targets in a separate project.
    set(prefix "${build}/install")
    execute_process(COMMAND "${CMAKE_COMMAND}" --install "${build}" --config "${config}" --prefix "${prefix}"
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${root}/tests/install_consumer" -B "${build}/consumer"
        ${ARGN} "-DNablaNet_DIR=${prefix}/lib/cmake/NablaNet" COMMAND_ERROR_IS_FATAL ANY)
    build_and_test("${build}/consumer" "${config}")
endfunction()

function(check_ninja name variable program family config)
    if(DEFINED ${variable})
        get_filename_component(cxx "${${variable}}" ABSOLUTE)
        if(NOT EXISTS "${cxx}" OR IS_DIRECTORY "${cxx}")
            message(FATAL_ERROR "${variable} must point to a compiler executable. Got '${cxx}'")
        endif()
    else()
        find_program(cxx NAMES "${program}" NO_CACHE)
        if(NOT cxx)
            message(FATAL_ERROR "Cannot find ${program}. Pass -D${variable}=/path/to/${program} before -P.")
        endif()
    endif()

    # Keep the compiler's own linker and runtime DLLs first only for this check.
    get_filename_component(bin "${cxx}" DIRECTORY)
    set(original_path "$ENV{PATH}")
    if(WIN32)
        set(ENV{PATH} "${bin};${original_path}")
    else()
        set(ENV{PATH} "${bin}:${original_path}")
    endif()
    check_toolchain("${name}" "${family}" "${config}" "${cxx}"
        -G Ninja "-DCMAKE_CXX_COMPILER=${cxx}" "-DCMAKE_BUILD_TYPE=${config}")
    set(ENV{PATH} "${original_path}")
endfunction()

function(check_msvc)
    if(NOT WIN32)
        message(FATAL_ERROR "The MSVC check requires Windows.")
    endif()
    if(DEFINED MSVC_CXX)
        # An explicitly selected cl.exe needs a matching Developer shell.
        check_ninja(msvc MSVC_CXX cl.exe MSVC Release)
        return()
    endif()

    # The Visual Studio generator initializes the Windows SDK and C++ toolset
    # even in a regular shell. Match the installed major to a supported generator.
    find_program(vswhere vswhere.exe
        HINTS "$ENV{ProgramFiles\(x86\)}/Microsoft Visual Studio/Installer" NO_CACHE)
    if(vswhere)
        execute_process(COMMAND "${vswhere}" -latest -products * -requires
            Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion
            OUTPUT_VARIABLE version OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    endif()
    if(version MATCHES "^([0-9]+)\\.")
        set(major "${CMAKE_MATCH_1}")
        execute_process(COMMAND "${CMAKE_COMMAND}" -E capabilities
            OUTPUT_VARIABLE capabilities COMMAND_ERROR_IS_FATAL ANY)
        string(REGEX MATCH "Visual Studio ${major} [0-9]+" generator "${capabilities}")
        if(NOT generator)
            message(FATAL_ERROR "CMake lacks a generator for Visual Studio ${major}. Update CMake or use -DMSVC_CXX in a Developer shell.")
        endif()
        check_toolchain(msvc MSVC Release "${generator}" -G "${generator}" -A x64)
    elseif(DEFINED ONLY)
        message(FATAL_ERROR "Install the Visual Studio C++ desktop workload or pass -DMSVC_CXX in a Developer shell.")
    else()
        message(STATUS "Skipping MSVC because no Visual Studio C++ installation was detected.")
    endif()
endfunction()

if(gcc IN_LIST compilers)
    check_ninja(gcc GXX g++ GNU Release)
endif()
if(clang IN_LIST compilers)
    check_ninja(clang CLANGXX clang++ Clang Debug)
endif()
if(msvc IN_LIST compilers)
    check_msvc()
endif()
