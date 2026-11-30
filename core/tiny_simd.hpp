/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_HPP
#define TINY_SIMD_HPP

//=============================================================================
// Feather SIMD — 一份 SIMD 抽象的参考实现
//
// 这份代码的目的不是"最快的向量库"，而是回答一个问题：
//
//     用模板把 SIMD 包起来，到底值不值得？
//
// 结论在 DESIGN.md 和 BENCHMARKS.md 里，简单说：
//
//   * 逐元素算术（add/mul/min/max/affine）  →  编译器 -O3 已经做到，手写约 1.0x
//   * 跨宽度打包 + 指定舍入（quantize）     →  手写约 2.9x，但必须先融合
//   * 而"融合"是 vec<T,N> 这种模型表达不了的
//
// 所以这份实现诚实地把 vec<T,N> 用在它擅长的元素级语义上，
// 并把融合 kernel 放进 example/ 里作为对照。
//
// 结构：
//   core/base.hpp   所有平台共用的骨架（通用回退 + vec 前端）
//   core/neon.hpp   ARM NEON 的原生寄存器与快路径
//   core/avx2.hpp   x86 AVX2 的原生寄存器与快路径
//
// 平台检测完全在本文件内完成，不需要任何外部 -D 开关。
//=============================================================================

//-----------------------------------------------------------------------------
// 平台自检测
//-----------------------------------------------------------------------------

// NEON 快路径只在"64 位 ARM + clang/gcc"打开。
// 原因不是别的平台不行，而是这份参考实现只在它打开的地方做过验证——
// 一份参考实现里不该出现作者从没跑过的代码。
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__)) \
    && !defined(TINY_SIMD_NO_NEON)
#  define TINY_SIMD_NEON 1
#endif

// x86 的"是不是 64 位"没有统一宏：GCC/Clang 用 __x86_64__，
// MSVC 用 _M_X64 / _M_AMD64，而且 MSVC 从不定义 __x86_64__。
// 这个坑是 CI 加 /arch:AVX2 之后、靠 backend_probe 的编译期断言抓出来的：
// 在那之前 AVX2 后端在 MSVC 上从来没被启用过，CI 却是绿的。
#if (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) \
    && (defined(__AVX2__) || defined(_M_AVX2)) && !defined(TINY_SIMD_NO_AVX2)
#  define TINY_SIMD_AVX2 1
#endif

// 想强制走通用回退时有话可说
#if defined(TINY_SIMD_FORCE_SCALAR)
#  undef TINY_SIMD_NEON
#  undef TINY_SIMD_AVX2
#endif

#include "base.hpp"
#include "neon.hpp"
#include "avx2.hpp"

#endif // TINY_SIMD_HPP
