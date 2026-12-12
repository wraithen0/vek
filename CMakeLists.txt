cmake_minimum_required(VERSION 3.16)
project(vek VERSION 1.2.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

set(VEK_SOURCES src/scalar/kernels.c src/dispatch.c)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    list(APPEND VEK_SOURCES src/x86/sse2.c src/x86/avx2.c)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        list(APPEND VEK_SOURCES src/x86/avx512.c)
        add_compile_definitions(VEK_HAVE_AVX512=1)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    list(APPEND VEK_SOURCES src/arm/neon.c)
endif()

add_library(vek SHARED ${VEK_SOURCES})
add_library(vek_static STATIC ${VEK_SOURCES})
target_compile_definitions(vek PRIVATE VEK_BUILDING)
target_compile_definitions(vek_static PRIVATE VEK_BUILDING)
target_include_directories(vek PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_include_directories(vek_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
set_target_properties(vek PROPERTIES
    OUTPUT_NAME vek
    VERSION 1.2.0
    SOVERSION 1)
set_target_properties(vek_static PROPERTIES OUTPUT_NAME vek)
if(NOT BUILD_SHARED_LIBS AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    # Installed Windows static consumers get no dllimport; POSIX hides nothing either.
    target_compile_definitions(vek_static INTERFACE VEK_STATIC)
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vek PRIVATE -Wall -Wextra -pedantic -fvisibility=hidden)
    target_compile_options(vek_static PRIVATE -Wall -Wextra -pedantic -fvisibility=hidden)
    set_source_files_properties(src/scalar/kernels.c PROPERTIES
        COMPILE_FLAGS "-fno-tree-vectorize -ffp-contract=off")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        set_source_files_properties(src/x86/sse2.c PROPERTIES COMPILE_FLAGS "-msse2")
        set_source_files_properties(src/x86/avx2.c PROPERTIES
            COMPILE_FLAGS "-msse2 -mavx -mavx2 -mfma")
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            set_source_files_properties(src/x86/avx512.c PROPERTIES
                COMPILE_FLAGS "-msse2 -mavx -mavx2 -mfma -mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx512vnni -mavx512vpopcntdq")
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        set_source_files_properties(src/arm/neon.c PROPERTIES
            COMPILE_FLAGS "-march=armv8-a+simd")
    endif()
elseif(MSVC)
    set_source_files_properties(src/x86/sse2.c PROPERTIES COMPILE_FLAGS "/arch:SSE2")
    set_source_files_properties(src/x86/avx2.c PROPERTIES COMPILE_FLAGS "/arch:AVX2")
endif()

find_package(Threads REQUIRED)
if(UNIX)
    target_link_libraries(vek PUBLIC m Threads::Threads)
    target_link_libraries(vek_static PUBLIC m Threads::Threads)
else()
    target_link_libraries(vek PUBLIC Threads::Threads)
    target_link_libraries(vek_static PUBLIC Threads::Threads)
endif()

if(UNIX AND NOT APPLE)
    target_link_options(vek PRIVATE
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/libvek.map")
endif()

function(vek_test name src)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE vek_static)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND name STREQUAL "test_diff")
        target_compile_options(${name} PRIVATE -fno-tree-vectorize -ffp-contract=off)
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()

enable_testing()
vek_test(test_kernels tests/test_kernels.c)
vek_test(test_backends tests/test_backends.c)
vek_test(test_diff tests/test_diff.c)

# The example only prints; a smoke test has to be able to fail.
add_executable(example_basic examples/c/basic.c)
target_link_libraries(example_basic PRIVATE vek_static)
add_test(NAME example_smoke COMMAND example_basic)

include(GNUInstallDirs)
set(PREFIX ${CMAKE_INSTALL_PREFIX})
set(LIBDIR ${CMAKE_INSTALL_FULL_LIBDIR})
set(INCLUDEDIR ${CMAKE_INSTALL_FULL_INCLUDEDIR})
configure_file(pkgconfig/vek.pc.in ${CMAKE_CURRENT_BINARY_DIR}/vek.pc @ONLY)
install(TARGETS vek vek_static
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/vek.h src/internal.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/vek.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
