/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_TEST_ORACLE_HPP
#define TINY_SIMD_TEST_ORACLE_HPP

//=============================================================================
// 独立标量参考实现（oracle）
//
// 这份文件刻意不包含 tiny_simd 的任何头文件，也刻意用最笨的写法：
// 一个 for 循环，一次一个元素。它就是"语义本身"。
//
// 对拍测试的全部意义在于：oracle 和被测实现不能共享代码。
// 如果两者都调用同一个 helper，测试就只能证明代码自洽，不能证明它对。
//=============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace oracle {

#define ORACLE_BINARY(NAME, EXPR)                                       \
    template<typename T, size_t N>                                      \
    inline void NAME(const T* a, const T* b, T* o) {                    \
        for (size_t i = 0; i < N; ++i) o[i] = T(EXPR);                  \
    }

ORACLE_BINARY(add, a[i] + b[i])
ORACLE_BINARY(sub, a[i] - b[i])
ORACLE_BINARY(mul, a[i] * b[i])
ORACLE_BINARY(div, a[i] / b[i])
ORACLE_BINARY(vmin, a[i] < b[i] ? a[i] : b[i])
ORACLE_BINARY(vmax, a[i] > b[i] ? a[i] : b[i])
ORACLE_BINARY(bit_and, a[i] & b[i])
ORACLE_BINARY(bit_or, a[i] | b[i])
ORACLE_BINARY(bit_xor, a[i] ^ b[i])
#undef ORACLE_BINARY

template<typename T, size_t N>
inline void neg(const T* a, T* o) {
    for (size_t i = 0; i < N; ++i) o[i] = T(-a[i]);
}

template<typename T, size_t N>
inline void vabs(const T* a, T* o) {
    for (size_t i = 0; i < N; ++i) o[i] = T(a[i] < T(0) ? -a[i] : a[i]);
}

template<typename T, size_t N>
inline void bit_not(const T* a, T* o) {
    for (size_t i = 0; i < N; ++i) o[i] = T(~a[i]);
}

template<typename T, size_t N>
inline void fma(const T* a, const T* b, const T* c, T* o) {
    for (size_t i = 0; i < N; ++i) o[i] = T(std::fma(a[i], b[i], c[i]));
}

// 归约：按 lane 顺序串行累加。
// 注意这和 SIMD 的归约顺序不同（浮点加法不满足结合律），
// 所以 reduce_sum 不参与"逐位一致"断言，只做相对误差比较。
template<typename T, size_t N>
inline T reduce_sum(const T* a) {
    T s = T(0);
    for (size_t i = 0; i < N; ++i) s = T(s + a[i]);
    return s;
}

template<typename T, size_t N>
inline T reduce_min(const T* a) {
    T m = a[0];
    for (size_t i = 1; i < N; ++i) m = a[i] < m ? a[i] : m;
    return m;
}

template<typename T, size_t N>
inline T reduce_max(const T* a) {
    T m = a[0];
    for (size_t i = 1; i < N; ++i) m = a[i] > m ? a[i] : m;
    return m;
}

// 整数 -> float
template<typename Tint, size_t N>
inline void to_float(const Tint* a, float* o) {
    for (size_t i = 0; i < N; ++i) o[i] = float(a[i]);
}

// float -> 整数（round-to-nearest, ties-to-even）
template<typename Tout, typename Tf, size_t N>
inline void to_int(const Tf* a, Tout* o) {
    for (size_t i = 0; i < N; ++i) o[i] = Tout(std::nearbyint(a[i]));
}

// 扩宽 / 收窄：类型由调用方显式给出，oracle 不猜
template<typename To, typename T, size_t N>
inline void convert(const T* a, To* o) {
    for (size_t i = 0; i < N; ++i) o[i] = To(a[i]);
}

template<typename To, typename T, size_t N>
inline void convert_sat(const T* a, To* o) {
    for (size_t i = 0; i < N; ++i) {
        T x = a[i];
        const T lo = T(std::numeric_limits<To>::min());
        const T hi = T(std::numeric_limits<To>::max());
        if (x < lo) x = lo;
        if (x > hi) x = hi;
        o[i] = To(x);
    }
}

} // namespace oracle

#endif
