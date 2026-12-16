cmake_minimum_required(VERSION 3.18)
project(tiiny_xh2_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Only build the Linux XH2A ioctl extension on Linux (especially aarch64 Tiiny Pocket).
# Non-Linux hosts can still install the pure-Python package cleanly.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    find_package(Threads REQUIRED)

    pybind11_add_module(_xh2_direct MODULE
        csrc/bindings.cpp
        csrc/direct/artifact.cpp
        csrc/direct/device.cpp
        csrc/direct/fast_mem.cpp
        csrc/direct/fast_memcpy.cpp
        csrc/direct/graph_instance.cpp
        csrc/direct/layout.cpp
        csrc/direct/weight_package.cpp
        csrc/direct/weight_store.cpp
        csrc/direct/zero_fill.cpp
    )

    target_include_directories(_xh2_direct PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/direct"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/third_party"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/third_party/flatbuffers"
    )

    target_compile_definitions(_xh2_direct PRIVATE
        FMT_HEADER_ONLY=1
        TIINY_XH2_COPY_HMM_PATH="${CMAKE_CURRENT_SOURCE_DIR}/csrc/direct/assets/copy_4mb.hmm"
        TIINY_XH2_ZERO_FILL_HMM_PATH="${CMAKE_CURRENT_SOURCE_DIR}/csrc/direct/assets/zero_fill_4mb.hmm"
    )

    target_compile_options(_xh2_direct PRIVATE
        -O3
        -fvisibility=hidden
        -Wno-unused-parameter
    )

    target_link_libraries(_xh2_direct PRIVATE Threads::Threads)

    install(TARGETS _xh2_direct DESTINATION tiiny_runtime)
endif()

option(TIINY_XH2_BUILD_TESTS "Build the O_DIRECT reader unit test" OFF)
if(TIINY_XH2_BUILD_TESTS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    enable_testing()
    add_executable(odirect_reader_test csrc/tests/odirect_reader_test.cpp)
    target_include_directories(odirect_reader_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
    target_compile_options(odirect_reader_test PRIVATE -g -fsanitize=address,undefined -fno-sanitize-recover=all)
    target_link_options(odirect_reader_test PRIVATE -fsanitize=address,undefined)
    add_test(NAME odirect_reader COMMAND odirect_reader_test)
endif()
