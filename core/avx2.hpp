/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_AVX2_HPP
#define TINY_SIMD_AVX2_HPP

#include "base.hpp"

#ifdef TINY_SIMD_AVX2

#include <immintrin.h>

namespace tiny_simd {

//=============================================================================
// x86 AVX2 后端
//
// 结构与 neon.hpp 完全对称：6 个原语 + 少量算子覆盖。
//
// 注意一个刻意保留的不对称：
//   NEON 的原生字节宽度是 16，AVX2 是 32。
//   所以 vec<int8_t,16> 在 ARM 上是原生的，在 x86 上会回退到通用数组。
//   这不是缺陷，是这个抽象模型的真实约束——一条 vec<T,N> 类型的原生与否
//   由平台决定，而用户看不出来。DESIGN.md 里把这一条列为主要成本。
//
// FMA：__AVX2__ 并不蕴含 FMA3，所以 fma 覆盖单独用宏守卫。
//=============================================================================

//-----------------------------------------------------------------------------
// 原语层
//-----------------------------------------------------------------------------

template<>
struct batch_policy<float, 8> {
    using reg = __m256;
    static constexpr size_t size = 8;
    static reg zero()                { return _mm256_setzero_ps(); }
    static reg set1(float s)         { return _mm256_set1_ps(s); }
    static reg load(const float* p)  { return _mm256_loadu_ps(p); }
    static void store(float* p, const reg& r) { _mm256_storeu_ps(p, r); }
    static float get(const reg& r, size_t i) {
        alignas(32) float t[8];
        _mm256_storeu_ps(t, r);
        return t[i];
    }
};

template<>
struct batch_policy<float, 4> {
    using reg = __m128;
    static constexpr size_t size = 4;
    static reg zero()                { return _mm_setzero_ps(); }
    static reg set1(float s)         { return _mm_set1_ps(s); }
    static reg load(const float* p)  { return _mm_loadu_ps(p); }
    static void store(float* p, const reg& r) { _mm_storeu_ps(p, r); }
    static float get(const reg& r, size_t i) {
        alignas(16) float t[4];
        _mm_storeu_ps(t, r);
        return t[i];
    }
};

template<>
struct batch_policy<int32_t, 8> {
    using reg = __m256i;
    static constexpr size_t size = 8;
    static reg zero()                  { return _mm256_setzero_si256(); }
    static reg set1(int32_t s)         { return _mm256_set1_epi32(s); }
    static reg load(const int32_t* p)  { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static void store(int32_t* p, const reg& r) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), r); }
    static int32_t get(const reg& r, size_t i) {
        alignas(32) int32_t t[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(t), r);
        return t[i];
    }
};

template<>
struct batch_policy<int32_t, 4> {
    using reg = __m128i;
    static constexpr size_t size = 4;
    static reg zero()                  { return _mm_setzero_si128(); }
    static reg set1(int32_t s)         { return _mm_set1_epi32(s); }
    static reg load(const int32_t* p)  { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
    static void store(int32_t* p, const reg& r) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), r); }
    static int32_t get(const reg& r, size_t i) {
        alignas(16) int32_t t[4];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(t), r);
        return t[i];
    }
};

template<>
struct batch_policy<int16_t, 16> {
    using reg = __m256i;
    static constexpr size_t size = 16;
    static reg zero()                  { return _mm256_setzero_si256(); }
    static reg set1(int16_t s)         { return _mm256_set1_epi16(s); }
    static reg load(const int16_t* p)  { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static void store(int16_t* p, const reg& r) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), r); }
    static int16_t get(const reg& r, size_t i) {
        alignas(32) int16_t t[16];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(t), r);
        return t[i];
    }
};

template<>
struct batch_policy<int8_t, 32> {
    using reg = __m256i;
    static constexpr size_t size = 32;
    static reg zero()                  { return _mm256_setzero_si256(); }
    static reg set1(int8_t s)          { return _mm256_set1_epi8(s); }
    static reg load(const int8_t* p)   { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    static void store(int8_t* p, const reg& r) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), r); }
    static int8_t get(const reg& r, size_t i) {
        alignas(32) int8_t t[32];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(t), r);
        return t[i];
    }
};

//-----------------------------------------------------------------------------
// 算子层
//-----------------------------------------------------------------------------

template<>
struct kern<float, 8> : kern_fallback<float, 8> {
    static reg add(reg a, reg b) { return _mm256_add_ps(a, b); }
    static reg sub(reg a, reg b) { return _mm256_sub_ps(a, b); }
    static reg mul(reg a, reg b) { return _mm256_mul_ps(a, b); }
    static reg div(reg a, reg b) { return _mm256_div_ps(a, b); }
    static reg neg(reg a)        { return _mm256_xor_ps(a, _mm256_set1_ps(-0.0f)); }
    static reg min(reg a, reg b) { return _mm256_min_ps(a, b); }
    static reg max(reg a, reg b) { return _mm256_max_ps(a, b); }
    static reg fma(reg a, reg b, reg c) { return _mm256_fmadd_ps(a, b, c); }
    // 归约顺序和标量不同，结果不保证逐位一致（浮点加法不满足结合律）
    static float reduce_sum(reg a) {
        __m128 lo = _mm256_castps256_ps128(a);
        __m128 hi = _mm256_extractf128_ps(a, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    }
};

template<>
struct kern<float, 4> : kern_fallback<float, 4> {
    static reg add(reg a, reg b) { return _mm_add_ps(a, b); }
    static reg sub(reg a, reg b) { return _mm_sub_ps(a, b); }
    static reg mul(reg a, reg b) { return _mm_mul_ps(a, b); }
    static reg div(reg a, reg b) { return _mm_div_ps(a, b); }
    static reg neg(reg a)        { return _mm_xor_ps(a, _mm_set1_ps(-0.0f)); }
    static reg min(reg a, reg b) { return _mm_min_ps(a, b); }
    static reg max(reg a, reg b) { return _mm_max_ps(a, b); }
    static reg fma(reg a, reg b, reg c) { return _mm_fmadd_ps(a, b, c); }
    static float reduce_sum(reg a) {
        __m128 s = _mm_hadd_ps(a, a);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    }
};

template<>
struct kern<int32_t, 8> : kern_fallback<int32_t, 8> {
    static reg add(reg a, reg b) { return _mm256_add_epi32(a, b); }
    static reg sub(reg a, reg b) { return _mm256_sub_epi32(a, b); }
    static reg mul(reg a, reg b) { return _mm256_mullo_epi32(a, b); }
    static reg neg(reg a)        { return _mm256_sub_epi32(_mm256_setzero_si256(), a); }
    static reg min(reg a, reg b) { return _mm256_min_epi32(a, b); }
    static reg max(reg a, reg b) { return _mm256_max_epi32(a, b); }
    static reg abs(reg a)        { return _mm256_abs_epi32(a); }
};

template<>
struct kern<int32_t, 4> : kern_fallback<int32_t, 4> {
    static reg add(reg a, reg b) { return _mm_add_epi32(a, b); }
    static reg sub(reg a, reg b) { return _mm_sub_epi32(a, b); }
    static reg mul(reg a, reg b) { return _mm_mullo_epi32(a, b); }
    static reg neg(reg a)        { return _mm_sub_epi32(_mm_setzero_si128(), a); }
    static reg min(reg a, reg b) { return _mm_min_epi32(a, b); }
    static reg max(reg a, reg b) { return _mm_max_epi32(a, b); }
    static reg abs(reg a)        { return _mm_abs_epi32(a); }
};

template<>
struct kern<int16_t, 16> : kern_fallback<int16_t, 16> {
    static reg add(reg a, reg b) { return _mm256_add_epi16(a, b); }
    static reg sub(reg a, reg b) { return _mm256_sub_epi16(a, b); }
    static reg mul(reg a, reg b) { return _mm256_mullo_epi16(a, b); }
    static reg neg(reg a)        { return _mm256_sub_epi16(_mm256_setzero_si256(), a); }
    static reg min(reg a, reg b) { return _mm256_min_epi16(a, b); }
    static reg max(reg a, reg b) { return _mm256_max_epi16(a, b); }
    static reg abs(reg a)        { return _mm256_abs_epi16(a); }
};

template<>
struct kern<int8_t, 32> : kern_fallback<int8_t, 32> {
    static reg add(reg a, reg b) { return _mm256_add_epi8(a, b); }
    static reg sub(reg a, reg b) { return _mm256_sub_epi8(a, b); }
    static reg neg(reg a)        { return _mm256_sub_epi8(_mm256_setzero_si256(), a); }
    static reg min(reg a, reg b) { return _mm256_min_epi8(a, b); }
    static reg max(reg a, reg b) { return _mm256_max_epi8(a, b); }
    static reg abs(reg a)        { return _mm256_abs_epi8(a); }
    // 注意：AVX2 没有 8 位乘法，mul 自动继承通用实现
};

} // namespace tiny_simd

#endif // TINY_SIMD_AVX2

#endif // TINY_SIMD_AVX2_HPP
