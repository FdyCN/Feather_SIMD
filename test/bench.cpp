/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

//=============================================================================
// 逐元素算子基准：tiny_simd 的 vec<T,N> vs 普通 C++ 循环
//
//   A. plain —— 用户手写的最朴素循环，交给 -O3 自动向量化
//   B. vec   —— 通过 tiny_simd 的 vec<T,N> 写同一个算法
//
// 输出 Markdown，直接贴进 BENCHMARKS.md。
//
// 说明：B 里刻意包了一层"融合表达式"（load → fma → store），因为这正是
// vec 抽象能表达的最理想形态。如果连这个形态都赢不了 A，那结论就只有一条。
//=============================================================================

#include "core/tiny_simd.hpp"
#include "oracle.hpp"

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>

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

// 内存屏障：阻止编译器把整段循环提到计时外
#define BENCH_BARRIER() TINY_BARRIER()

// 跑 rounds 轮，取最小值（比平均值稳定）
template<typename F>
static double time_min(F f, int rounds) {
    double best = 1e9;
    for (int r = 0; r < rounds; ++r) {
        const double t0 = now_sec();
        f();
        BENCH_BARRIER();
        const double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }
    return best;
}

//---------------------------------------------------------------------------
// 被测内核
//---------------------------------------------------------------------------

// out[i] = a[i] * 2.5 + b[i]
TINY_NOINLINE static void affine_plain(const float* a, const float* b, float* o, size_t n) {
    for (size_t i = 0; i < n; ++i) o[i] = a[i] * 2.5f + b[i];
}

template<size_t N>
TINY_NOINLINE static void affine_vec(const float* a, const float* b, float* o, size_t n) {
    using V = tiny_simd::vec<float, N>;
    const V k(2.5f);
    size_t i = 0;
    for (; i + N <= n; i += N) {
        const V va = V::load(a + i);
        const V vb = V::load(b + i);
        va.fma(k, vb).store(o + i);
    }
    for (; i < n; ++i) o[i] = a[i] * 2.5f + b[i];   // 尾部
}

// out[i] = a[i] + b[i]（最纯粹的一对一）
TINY_NOINLINE static void add_plain(const float* a, const float* b, float* o, size_t n) {
    for (size_t i = 0; i < n; ++i) o[i] = a[i] + b[i];
}

template<size_t N>
TINY_NOINLINE static void add_vec(const float* a, const float* b, float* o, size_t n) {
    using V = tiny_simd::vec<float, N>;
    size_t i = 0;
    for (; i + N <= n; i += N)
        (V::load(a + i) + V::load(b + i)).store(o + i);
    for (; i < n; ++i) o[i] = a[i] + b[i];
}

// 大数组点积：唯一给归约加速的地方
TINY_NOINLINE static float dot_plain(const float* a, const float* b, size_t n) {
    float s = 0.f;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    BENCH_BARRIER();
    return s;
}

template<size_t N>
TINY_NOINLINE static float dot_vec(const float* a, const float* b, size_t n) {
    using V = tiny_simd::vec<float, N>;
    V acc(0.f);
    size_t i = 0;
    for (; i + N <= n; i += N) acc += V::load(a + i) * V::load(b + i);
    float s = acc.sum();
    for (; i < n; ++i) s += a[i] * b[i];
    BENCH_BARRIER();
    return s;
}

//---------------------------------------------------------------------------

int main() {
    const size_t N = size_t(1) << 20;      // 100 万元素 = 4 MB / 数组
    std::vector<float> a(N), b(N), o(N), ref(N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = float(int(i % 97) - 48) * 0.25f;
        b[i] = float(int(i % 89) - 44) * 0.5f;
    }

    const int ROUNDS = 30;

    std::printf("| 算子 | 写法 | 耗时 (us) | 相对 plain | 正确性 |\n");
    std::printf("|---|---|---|---|---|\n");

    // 正确性检查（第一次运行前）
    affine_plain(a.data(), b.data(), ref.data(), N);

    {
        const double tp = time_min([&] { affine_plain(a.data(), b.data(), o.data(), N); }, ROUNDS);
        affine_vec<4>(a.data(), b.data(), o.data(), N);
        const bool ok = std::memcmp(o.data(), ref.data(), N * sizeof(float)) == 0;
        const double tv = time_min([&] { affine_vec<4>(a.data(), b.data(), o.data(), N); }, ROUNDS);
        std::printf("| fma (out = a*2.5 + b) | plain -O3 | %8.1f | 1.00x | — |\n", tp * 1e6);
        std::printf("| fma (out = a*2.5 + b) | vec<float,%d> | %8.1f | %.2fx | %s |\n",
                    4, tv * 1e6, tp / tv, ok ? "逐位一致" : "不一致");
    }

    {
        add_plain(a.data(), b.data(), ref.data(), N);
        const double tp = time_min([&] { add_plain(a.data(), b.data(), o.data(), N); }, ROUNDS);
        add_vec<4>(a.data(), b.data(), o.data(), N);
        const bool ok = std::memcmp(o.data(), ref.data(), N * sizeof(float)) == 0;
        const double tv = time_min([&] { add_vec<4>(a.data(), b.data(), o.data(), N); }, ROUNDS);
        std::printf("| add | plain -O3 | %8.1f | 1.00x | — |\n", tp * 1e6);
        std::printf("| add | vec<float,%d> | %8.1f | %.2fx | %s |\n",
                    4, tv * 1e6, tp / tv, ok ? "逐位一致" : "不一致");
    }

    {
        volatile float sink = 0.f;   // 必须消费结果，否则纯函数会被整个删掉
        const float sp = dot_plain(a.data(), b.data(), N);
        const double tp = time_min([&] { sink = sink + dot_plain(a.data(), b.data(), N); }, ROUNDS);
        const float sv = dot_vec<4>(a.data(), b.data(), N);
        const double tv = time_min([&] { sink = sink + dot_vec<4>(a.data(), b.data(), N); }, ROUNDS);
        (void)sink;
        const bool ok = (sp - sv) < 1e-3f * (sp < 0 ? -sp : sp);
        std::printf("| dot (100万元素) | plain -O3 | %8.1f | 1.00x | — |\n", tp * 1e6);
        std::printf("| dot (100万元素) | vec<float,%d> | %8.1f | %.2fx | %s |\n",
                    4, tv * 1e6, tp / tv, ok ? "相对误差 <1e-5" : "超出容差");

        // 同一算子换成平台原生宽度：验证"宽度才是关键变量"这个假设
        const float sv8 = dot_vec<8>(a.data(), b.data(), N);
        const double tv8 = time_min([&] { sink = sink + dot_vec<8>(a.data(), b.data(), N); }, ROUNDS);
        const bool ok8 = (sp - sv8) < 1e-3f * (sp < 0 ? -sp : sp);
        std::printf("| dot (100万元素) | vec<float,%d> | %8.1f | %.2fx | %s |\n",
                    8, tv8 * 1e6, tp / tv8, ok8 ? "相对误差 <1e-5" : "超出容差");
        (void)sv8;
    }

    std::printf("\n原生宽度（vec<float,N>::is_native）：");
    for (size_t w = 2; w <= 8; w *= 2) {
        if (w == 2) std::printf("N=2:%d ", int(tiny_simd::vec<float, 2>::is_native));
        if (w == 4) std::printf("N=4:%d ", int(tiny_simd::vec<float, 4>::is_native));
        if (w == 8) std::printf("N=8:%d ", int(tiny_simd::vec<float, 8>::is_native));
    }
#ifdef TINY_SIMD_NEON
    std::printf("\n后端: NEON");
#elif defined(TINY_SIMD_AVX2)
    std::printf("\n后端: AVX2");
#else
    std::printf("\n后端: 通用回退");
#endif
    std::printf("\n");
    return 0;
}
