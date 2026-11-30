/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_TEST_HARNESS_HPP
#define TINY_SIMD_TEST_HARNESS_HPP

//=============================================================================
// 极简测试骨架
//
// 刻意不用 GoogleTest：这个项目的卖点之一是"零依赖"，
// 测试却要拉一个 submodule，说不通。整个骨架不到 40 行。
//=============================================================================

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>

namespace tst {

inline int& failures() { static int f = 0; return f; }
inline int& checks()   { static int c = 0; return c; }

inline void report(const char* file, int line, const std::string& msg) {
    ++failures();
    std::printf("  FAIL  %s:%d\n        %s\n", file, line, msg.c_str());
}

// 用可变参数宏，才能接受 vec<T, N> 这种带逗号的表达式
#define TST_CHECK(...)                                                         \
    do {                                                                       \
        ++tst::checks();                                                       \
        if (!(__VA_ARGS__)) tst::report(__FILE__, __LINE__, #__VA_ARGS__);      \
    } while (0)

// 浮点归约不保证逐位一致（加法不满足结合律），用相对误差比较
inline bool close_rel(float got, float want, float rel) {
    const float scale = want < 0.f ? -want : want;
    const float diff = got > want ? got - want : want - got;
    return diff <= rel * (scale > 1.f ? scale : 1.f);
}

// 确定性伪随机，失败可复现
struct rng {
    uint32_t s;
    explicit rng(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return s;
    }
    int range(int lo, int hi) { return lo + int(next() % uint32_t(hi - lo + 1)); }
};

// 生成"不会踩 NaN/Inf/±0"的值，让逐位比较有意义
inline float make_float(rng& r) { return float(r.range(-2048, 2048)) * 0.125f; }

inline int summarize(const char* title) {
    std::printf("%-46s %3d 项检查, %d 处失败\n", title, tst::checks(), tst::failures());
    return tst::failures() == 0 ? 0 : 1;
}

} // namespace tst

#endif
