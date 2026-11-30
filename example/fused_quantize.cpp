/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

//=============================================================================
// 对照实验：float -> int8 量化
//
// 这个文件存在的唯一目的，是证明一件从 vec<T,N> 里看不出来的事：
//
//   同一个算法，写成"两步、每步一个 vec 算子"，比朴素标量循环还慢；
//   写成"一条融合流水线"，能快 2.9 倍。
//
// 而那 2.9 倍不在"向量类型"里，在"融合"里。vec<T,N> 的模型
// （一个算子返回一个值）结构上就表达不了融合，所以这一课只能放在
// 抽象之外用具体 kernel 来讲。
//
// 四个变体：
//   A. scalar_round   标量 + nearbyint           ← 语义基准（正确）
//   B. scalar_trunc   标量 + 直接截断             ← 快但错，用来说明"快"可以很廉价
//   C. via_vec        用 vec<T,N> 分两步物化       ← 抽象的表达方式
//   D. fused_neon     clamp+舍入+打包融合成一条    ← 真正的收益所在
//
// D 只在 aarch64 上提供；其它平台自动跳过。
//=============================================================================

#include "core/tiny_simd.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>

#ifdef TINY_SIMD_NEON
#include <arm_neon.h>
#endif

// 便携层：MSVC 没有 asm volatile / __attribute__，也没有 POSIX 计时
#if defined(_MSC_VER)
#  include <intrin.h>
#  define TINY_NOINLINE __declspec(noinline)
#  define TINY_BARRIER() _ReadWriteBarrier()
#else
#  define TINY_NOINLINE __attribute__((noinline))
#  define TINY_BARRIER() asm volatile("" ::: "memory")
#endif
#include <chrono>

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}
#define BARRIER() TINY_BARRIER()

template<typename F>
static double time_min(F f, int rounds) {
    double best = 1e9;
    for (int r = 0; r < rounds; ++r) {
        const double t0 = now_sec();
        f();
        BARRIER();
        const double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }
    return best;
}

//---------------------------------------------------------------------------
// A. 语义基准：clamp 到 [-128,127]，round-to-nearest-even
//---------------------------------------------------------------------------
TINY_NOINLINE
static void scalar_round(const float* in, int8_t* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = in[i];
        v = v < -128.f ? -128.f : (v > 127.f ? 127.f : v);
        out[i] = int8_t(std::nearbyint(v));
    }
}

//---------------------------------------------------------------------------
// B. 快但错：直接向零截断
//---------------------------------------------------------------------------
TINY_NOINLINE
static void scalar_trunc(const float* in, int8_t* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = in[i];
        v = v < -128.f ? -128.f : (v > 127.f ? 127.f : v);
        out[i] = int8_t(v);
    }
}

//---------------------------------------------------------------------------
// C. 用 vec<T,N> 分两步做：先 int32，再窄化
//
// 注意中间必须落盘一个 int32 数组——因为 convert_to_int 返回的是
// vec<int32_t,4>，而收窄需要 vec<int16_t,4>，两个类型之间没有"不落盘"的桥。
// 这一步就是 2.9 倍变成 0.5 倍的全部原因。
//---------------------------------------------------------------------------
TINY_NOINLINE
static void via_vec(const float* in, int8_t* out, size_t n) {
    using namespace tiny_simd;
    std::vector<int32_t> tmp(n);

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vec<float, 4> v = vec<float, 4>::load(in + i);
        v = v.min_with(vec<float, 4>(127.f)).max_with(vec<float, 4>(-128.f));
        convert_to_int<int32_t>(v).store(&tmp[i]);
    }
    for (; i < n; ++i) {
        float x = in[i];
        x = x < -128.f ? -128.f : (x > 127.f ? 127.f : x);
        tmp[i] = int32_t(std::nearbyint(x));
    }

    i = 0;
    for (; i + 4 <= n; i += 4) {
        vec<int32_t, 4> s = vec<int32_t, 4>::load(&tmp[i]);
        convert_narrow_sat(convert_narrow_sat(s)).store(out + i);
    }
    for (; i < n; ++i) out[i] = int8_t(tmp[i]);
}

//---------------------------------------------------------------------------
// D. 融合：clamp + 舍入 + 打包 + 存储，一条流水线
//---------------------------------------------------------------------------
#ifdef TINY_SIMD_NEON
TINY_NOINLINE
static void fused_neon(const float* in, int8_t* out, size_t n) {
    const float32x4_t lo = vdupq_n_f32(-128.f);
    const float32x4_t hi = vdupq_n_f32(127.f);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t a = vld1q_f32(in + i);
        float32x4_t b = vld1q_f32(in + i + 4);
        float32x4_t c = vld1q_f32(in + i + 8);
        float32x4_t d = vld1q_f32(in + i + 12);

        a = vmaxq_f32(vminq_f32(a, hi), lo);
        b = vmaxq_f32(vminq_f32(b, hi), lo);
        c = vmaxq_f32(vminq_f32(c, hi), lo);
        d = vmaxq_f32(vminq_f32(d, hi), lo);

        // vcvtnq：round-to-nearest-even，一条指令
        const int32x4_t ia = vcvtnq_s32_f32(a);
        const int32x4_t ib = vcvtnq_s32_f32(b);
        const int32x4_t ic = vcvtnq_s32_f32(c);
        const int32x4_t id = vcvtnq_s32_f32(d);

        // vqmovn：饱和收窄，两条指令把 16 个 int32 压成 16 个 int8
        const int16x8_t s0 = vcombine_s16(vqmovn_s32(ia), vqmovn_s32(ib));
        const int16x8_t s1 = vcombine_s16(vqmovn_s32(ic), vqmovn_s32(id));
        vst1q_s8(out + i, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
    }
    for (; i < n; ++i) {
        float v = in[i];
        v = v < -128.f ? -128.f : (v > 127.f ? 127.f : v);
        out[i] = int8_t(std::nearbyint(v));
    }
}
#endif

//---------------------------------------------------------------------------

int main() {
    const size_t n = size_t(1) << 20;

    std::vector<float> in(n);
    for (size_t i = 0; i < n; ++i)
        in[i] = std::sin(float(i) * 0.001f) * 400.f;

    std::vector<int8_t> ref(n), out(n);
    scalar_round(in.data(), ref.data(), n);

    const int ROUNDS = 20;

    struct row { const char* name; const char* note; double us; bool same; };
    std::vector<row> rows;

    {
        const double t = time_min([&] { scalar_round(in.data(), out.data(), n); }, ROUNDS);
        rows.push_back(row{"A. 标量 + nearbyint", "语义基准", t * 1e6, true});
    }
    {
        const double t = time_min([&] { scalar_trunc(in.data(), out.data(), n); }, ROUNDS);
        const bool same = std::memcmp(out.data(), ref.data(), n) == 0;
        rows.push_back(row{"B. 标量 + 截断", "更快，但舍入错了", t * 1e6, same});
    }
    {
        const double t = time_min([&] { via_vec(in.data(), out.data(), n); }, ROUNDS);
        const bool same = std::memcmp(out.data(), ref.data(), n) == 0;
        rows.push_back(row{"C. 用 vec<T,N> 分两步", "抽象的表达方式", t * 1e6, same});
    }
#ifdef TINY_SIMD_NEON
    {
        const double t = time_min([&] { fused_neon(in.data(), out.data(), n); }, ROUNDS);
        const bool same = std::memcmp(out.data(), ref.data(), n) == 0;
        rows.push_back(row{"D. 融合 NEON kernel", "clamp+舍入+打包一条流水线", t * 1e6, same});
    }
#endif

    const double base = rows[0].us;
    std::printf("| 变体 | 说明 | 耗时 (us) | 相对 A | 与 A 逐位一致 |\n");
    std::printf("|---|---|---|---|---|\n");
    for (size_t i = 0; i < rows.size(); ++i) {
        std::printf("| %s | %s | %7.1f | %.2fx | %s |\n",
                    rows[i].name, rows[i].note, rows[i].us,
                    base / rows[i].us,
                    rows[i].same ? "是" : "**否**");
    }
    std::printf("\n注：C 因为要落盘一个 int32 中间数组，比 A 还慢；\n");
    std::printf("    D 的收益来自融合，而不是来自\"用了 SIMD\"。\n");
    return 0;
}
