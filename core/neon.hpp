/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_NEON_HPP
#define TINY_SIMD_NEON_HPP

#include "base.hpp"

#ifdef TINY_SIMD_NEON

#include <arm_neon.h>

namespace tiny_simd {

//=============================================================================
// ARM NEON 后端（aarch64 + clang/gcc）
//
// 这里只写两样东西：
//   1. batch_policy<T,N> 特化 —— 把 6 个原语换成 NEON intrinsic
//   2. kern<T,N> 特化        —— 只覆盖"手写确实比通用实现快"的算子
//
// 覆盖原则（来自 BENCHMARKS.md 的实测）：
//   * 逐元素算术必须覆盖，否则每次都要落盘再载入，会比标量慢 3 倍以上。
//     但覆盖之后也只是打平编译器，不是优势。
//   * 归约必须覆盖，vaddvq 是一条指令，通用实现是 N-1 次串行加法。
//   * 转换不覆盖 —— 它们需要和周边循环融合才有收益，单算子覆盖拿不到。
//
// 语义约定（与标量通用实现逐位一致）：
//   * div 用 vdivq_f32 真除法，不用 vrecpe 近似（旧版这里是 7.7e-6 误差）
//   * fma 用 vfmaq_f32，单次舍入；与通用实现的 std::fma 一致
//   * min/max 在 **NaN 和 ±0** 上与标量版本不同（NEON 遵循 IEEE minNum，
//     标量版本是 x<y?x:y）。这一条不保证跨后端一致，见 DESIGN.md "已知不一致"。
//=============================================================================

//-----------------------------------------------------------------------------
// 原语层：6 个函数换掉，其它什么都不用动
//-----------------------------------------------------------------------------

template<>
struct batch_policy<float, 4> {
    using reg = float32x4_t;
    static constexpr size_t size = 4;
    static reg zero()                { return vdupq_n_f32(0.0f); }
    static reg set1(float s)         { return vdupq_n_f32(s); }
    static reg load(const float* p)  { return vld1q_f32(p); }
    static void store(float* p, const reg& r) { vst1q_f32(p, r); }
    static float get(const reg& r, size_t i) {
        alignas(16) float t[4];
        vst1q_f32(t, r);
        return t[i];
    }
};

template<>
struct batch_policy<float, 2> {
    using reg = float32x2_t;
    static constexpr size_t size = 2;
    static reg zero()                { return vdup_n_f32(0.0f); }
    static reg set1(float s)         { return vdup_n_f32(s); }
    static reg load(const float* p)  { return vld1_f32(p); }
    static void store(float* p, const reg& r) { vst1_f32(p, r); }
    static float get(const reg& r, size_t i) {
        alignas(8) float t[2];
        vst1_f32(t, r);
        return t[i];
    }
};

template<>
struct batch_policy<int32_t, 4> {
    using reg = int32x4_t;
    static constexpr size_t size = 4;
    static reg zero()                  { return vdupq_n_s32(0); }
    static reg set1(int32_t s)         { return vdupq_n_s32(s); }
    static reg load(const int32_t* p)  { return vld1q_s32(p); }
    static void store(int32_t* p, const reg& r) { vst1q_s32(p, r); }
    static int32_t get(const reg& r, size_t i) {
        alignas(16) int32_t t[4];
        vst1q_s32(t, r);
        return t[i];
    }
};

template<>
struct batch_policy<int16_t, 8> {
    using reg = int16x8_t;
    static constexpr size_t size = 8;
    static reg zero()                  { return vdupq_n_s16(0); }
    static reg set1(int16_t s)         { return vdupq_n_s16(s); }
    static reg load(const int16_t* p)  { return vld1q_s16(p); }
    static void store(int16_t* p, const reg& r) { vst1q_s16(p, r); }
    static int16_t get(const reg& r, size_t i) {
        alignas(16) int16_t t[8];
        vst1q_s16(t, r);
        return t[i];
    }
};

template<>
struct batch_policy<int8_t, 16> {
    using reg = int8x16_t;
    static constexpr size_t size = 16;
    static reg zero()                  { return vdupq_n_s8(0); }
    static reg set1(int8_t s)          { return vdupq_n_s8(s); }
    static reg load(const int8_t* p)   { return vld1q_s8(p); }
    static void store(int8_t* p, const reg& r) { vst1q_s8(p, r); }
    static int8_t get(const reg& r, size_t i) {
        alignas(16) int8_t t[16];
        vst1q_s8(t, r);
        return t[i];
    }
};

template<>
struct batch_policy<uint8_t, 16> {
    using reg = uint8x16_t;
    static constexpr size_t size = 16;
    static reg zero()                    { return vdupq_n_u8(0); }
    static reg set1(uint8_t s)           { return vdupq_n_u8(s); }
    static reg load(const uint8_t* p)    { return vld1q_u8(p); }
    static void store(uint8_t* p, const reg& r) { vst1q_u8(p, r); }
    static uint8_t get(const reg& r, size_t i) {
        alignas(16) uint8_t t[16];
        vst1q_u8(t, r);
        return t[i];
    }
};

//-----------------------------------------------------------------------------
// 算子层：只覆盖值得覆盖的，其余继承 kern_fallback
//-----------------------------------------------------------------------------

template<>
struct kern<float, 4> : kern_fallback<float, 4> {
    static reg add(reg a, reg b) { return vaddq_f32(a, b); }
    static reg sub(reg a, reg b) { return vsubq_f32(a, b); }
    static reg mul(reg a, reg b) { return vmulq_f32(a, b); }
    static reg div(reg a, reg b) { return vdivq_f32(a, b); }
    static reg neg(reg a)        { return vnegq_f32(a); }
    static reg min(reg a, reg b) { return vminq_f32(a, b); }
    static reg max(reg a, reg b) { return vmaxq_f32(a, b); }
    static reg abs(reg a)        { return vabsq_f32(a); }
    static reg fma(reg a, reg b, reg c) { return vfmaq_f32(c, a, b); }
    static float reduce_sum(reg a) { return vaddvq_f32(a); }
};

template<>
struct kern<float, 2> : kern_fallback<float, 2> {
    static reg add(reg a, reg b) { return vadd_f32(a, b); }
    static reg sub(reg a, reg b) { return vsub_f32(a, b); }
    static reg mul(reg a, reg b) { return vmul_f32(a, b); }
    static reg div(reg a, reg b) { return vdiv_f32(a, b); }
    static reg neg(reg a)        { return vneg_f32(a); }
    static reg min(reg a, reg b) { return vmin_f32(a, b); }
    static reg max(reg a, reg b) { return vmax_f32(a, b); }
    static reg abs(reg a)        { return vabs_f32(a); }
    static reg fma(reg a, reg b, reg c) { return vfma_f32(c, a, b); }
    static float reduce_sum(reg a) { return vget_lane_f32(vpadd_f32(a, a), 0); }
};

template<>
struct kern<int32_t, 4> : kern_fallback<int32_t, 4> {
    static reg add(reg a, reg b) { return vaddq_s32(a, b); }
    static reg sub(reg a, reg b) { return vsubq_s32(a, b); }
    static reg mul(reg a, reg b) { return vmulq_s32(a, b); }
    static reg neg(reg a)        { return vnegq_s32(a); }
    static reg min(reg a, reg b) { return vminq_s32(a, b); }
    static reg max(reg a, reg b) { return vmaxq_s32(a, b); }
    static reg abs(reg a)        { return vabsq_s32(a); }
};

template<>
struct kern<int16_t, 8> : kern_fallback<int16_t, 8> {
    static reg add(reg a, reg b) { return vaddq_s16(a, b); }
    static reg sub(reg a, reg b) { return vsubq_s16(a, b); }
    static reg mul(reg a, reg b) { return vmulq_s16(a, b); }
    static reg neg(reg a)        { return vnegq_s16(a); }
    static reg min(reg a, reg b) { return vminq_s16(a, b); }
    static reg max(reg a, reg b) { return vmaxq_s16(a, b); }
    static reg abs(reg a)        { return vabsq_s16(a); }
};

template<>
struct kern<int8_t, 16> : kern_fallback<int8_t, 16> {
    static reg add(reg a, reg b) { return vaddq_s8(a, b); }
    static reg sub(reg a, reg b) { return vsubq_s8(a, b); }
    static reg mul(reg a, reg b) { return vmulq_s8(a, b); }
    static reg neg(reg a)        { return vnegq_s8(a); }
    static reg min(reg a, reg b) { return vminq_s8(a, b); }
    static reg max(reg a, reg b) { return vmaxq_s8(a, b); }
    static reg abs(reg a)        { return vabsq_s8(a); }
};

template<>
struct kern<uint8_t, 16> : kern_fallback<uint8_t, 16> {
    static reg add(reg a, reg b) { return vaddq_u8(a, b); }
    static reg sub(reg a, reg b) { return vsubq_u8(a, b); }
    static reg mul(reg a, reg b) { return vmulq_u8(a, b); }
    static reg min(reg a, reg b) { return vminq_u8(a, b); }
    static reg max(reg a, reg b) { return vmaxq_u8(a, b); }
};

} // namespace tiny_simd

#endif // TINY_SIMD_NEON

#endif // TINY_SIMD_NEON_HPP
