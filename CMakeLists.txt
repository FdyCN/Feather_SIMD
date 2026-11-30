cmake_minimum_required(VERSION 3.14)
project(FeatherSIMD
    VERSION 2.0.0
    DESCRIPTION "A SIMD abstraction reference implementation - and what it costs"
    LANGUAGES CXX
)

# 不设置 CMAKE_CXX_FLAGS_RELEASE、不加 -march=native、不加任何 ISA 开关。
# 头文件库不该替使用者决定目标平台；平台检测在 core/tiny_simd.hpp 里自己完成。

add_library(tiny_simd INTERFACE)
target_include_directories(tiny_simd INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(tiny_simd INTERFACE cxx_std_11)

# 所有产物统一进 build/bin，跨平台路径一致（MSVC 多配置生成器也一样）
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${cfg} ${CMAKE_BINARY_DIR}/bin)
endforeach()

option(TINY_SIMD_BUILD_TESTS    "构建对拍测试" ON)
option(TINY_SIMD_BUILD_BENCH    "构建基准程序" ON)
option(TINY_SIMD_BUILD_EXAMPLES "构建示例"     ON)

# CI 用：声明这个构建"应该"启用哪个后端，由 backend_probe 在编译期核对
set(TINY_SIMD_EXPECT_BACKEND "" CACHE STRING "NEON / AVX2 / FALLBACK（留空则不检查）")

if(TINY_SIMD_BUILD_TESTS)
    enable_testing()

    # 同一份测试跑两遍：默认（走原生后端）和强制通用回退
    add_executable(diff_test test/diff_test.cpp)
    target_link_libraries(diff_test PRIVATE tiny_simd)
    add_test(NAME diff_test COMMAND diff_test)

    # 编译期确认后端真的生效（见 test/backend_probe.cpp）
    add_executable(backend_probe test/backend_probe.cpp)
    target_link_libraries(backend_probe PRIVATE tiny_simd)
    if(TINY_SIMD_EXPECT_BACKEND)
        target_compile_definitions(backend_probe PRIVATE
            EXPECT_${TINY_SIMD_EXPECT_BACKEND})
    endif()
    add_test(NAME backend_probe COMMAND backend_probe)

    add_executable(diff_test_fallback test/diff_test.cpp)
    target_link_libraries(diff_test_fallback PRIVATE tiny_simd)
    target_compile_definitions(diff_test_fallback PRIVATE TINY_SIMD_FORCE_SCALAR)
    add_test(NAME diff_test_fallback COMMAND diff_test_fallback)
endif()

if(TINY_SIMD_BUILD_BENCH)
    add_executable(bench test/bench.cpp)
    target_link_libraries(bench PRIVATE tiny_simd)
    # 注册成测试，这样 CI 只靠 ctest 就能保证它至少能跑起来
    add_test(NAME bench COMMAND bench)
endif()

if(TINY_SIMD_BUILD_EXAMPLES)
    add_executable(fused_quantize example/fused_quantize.cpp)
    target_link_libraries(fused_quantize PRIVATE tiny_simd)
    add_test(NAME fused_quantize COMMAND fused_quantize)
endif()

# 单头文件：生成 + 独立编译。这一步保证"复制一个文件就能用"不是空话。
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND AND TINY_SIMD_BUILD_TESTS)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/amalgamate.py
        RESULT_VARIABLE amalgamate_rc
    )
    if(amalgamate_rc EQUAL 0)
        add_executable(single_header_check test/single_header.cpp)
        target_include_directories(single_header_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/single_include)
        add_test(NAME single_header_check COMMAND single_header_check)
    endif()
endif()

# 单头文件发布版：python3 scripts/amalgamate.py
add_custom_target(amalgamate
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/amalgamate.py
    COMMENT "生成 single_include/tiny_simd.hpp"
)

include(GNUInstallDirs)
install(DIRECTORY core/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tiny_simd FILES_MATCHING PATTERN "*.hpp")
install(TARGETS tiny_simd EXPORT FeatherSIMDTargets)
install(EXPORT FeatherSIMDTargets
    FILE FeatherSIMDTargets.cmake
    NAMESPACE FeatherSIMD::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/FeatherSIMD
)
