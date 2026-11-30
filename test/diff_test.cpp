/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

//=============================================================================
// 对拍测试：vec<T,N> 的每个算子都必须和独立标量 oracle 逐位一致
//
// 这份测试是整个项目的信任基础。旧版没有它，所以 NEON 的近似除法和
// 截断式取整活了半年没人发现。
//=============================================================================

#include "core/tiny_simd.hpp"
#include "oracle.hpp"
#include "harness.hpp"

#include <cstring>
#include <type_traits>

using namespace tiny_simd;

//---------------------------------------------------------------------------
// 取值生成：有符号用 [-100,100]，无符号用 [0,200]，避免 unsigned 下溢
//---------------------------------------------------------------------------

template<typename T>
inline typename std::enable_if<std::is_floating_point<T>::value, T>::type
make_val(tst::rng& r) { return T(tst::make_float(r)); }

template<typename T>
inline typename std::enable_if<std::is_integral<T>::value && std::is_signed<T>::value, T>::type
make_val(tst::rng& r) { return T(r.range(-100, 100)); }

template<typename T>
inline typename std::enable_if<std::is_integral<T>::value && std::is_unsigned<T>::value, T>::type
make_val(tst::rng& r) { return T(r.range(0, 200)); }

//---------------------------------------------------------------------------
// 逐位比较
//---------------------------------------------------------------------------

template<typename T, size_t N>
inline bool same_bits(const T* a, const T* b) {
    return std::memcmp(a, b, sizeof(T) * N) == 0;
}

#define DIFF_BIN(NAME, EXPR, OFN)                                              \
    do {                                                                       \
        T got[N]; T want[N];                                                   \
        (EXPR).store(got);                                                     \
        oracle::OFN<T, N>(a, b, want);                                         \
        ++tst::checks();                                                       \
        if (!same_bits<T, N>(got, want))                                       \
            tst::report(__FILE__, __LINE__, label + " -> " NAME);              \
    } while (0)

#define DIFF_UN(NAME, EXPR, OFN)                                               \
    do {                                                                       \
        T got[N]; T want[N];                                                   \
        (EXPR).store(got);                                                     \
        oracle::OFN<T, N>(a, want);                                            \
        ++tst::checks();                                                       \
        if (!same_bits<T, N>(got, want))                                       \
            tst::report(__FILE__, __LINE__, label + " -> " NAME);              \
    } while (0)


//---------------------------------------------------------------------------
// 前置声明（C++11 两阶段查找：依赖调用的候选集在定义点确定）
//---------------------------------------------------------------------------

template<typename T, size_t N>
typename std::enable_if<std::is_integral<T>::value, void>::type
test_bitwise(const std::string&, const T*, const T*, const vec<T, N>&, const vec<T, N>&);

template<typename T, size_t N>
typename std::enable_if<std::is_floating_point<T>::value, void>::type
test_bitwise(const std::string&, const T*, const T*, const vec<T, N>&, const vec<T, N>&);

template<typename T, size_t N>
typename std::enable_if<std::is_floating_point<T>::value, void>::type
test_reduce_sum(const std::string&, const T*, const vec<T, N>&);

template<typename T, size_t N>
typename std::enable_if<std::is_integral<T>::value, void>::type
test_reduce_sum(const std::string&, const T*, const vec<T, N>&);

template<typename T, size_t N>
typename std::enable_if<std::is_floating_point<T>::value, void>::type
test_fma(const std::string&, const T*, const T*, const T*,
         const vec<T, N>&, const vec<T, N>&, const vec<T, N>&);

template<typename T, size_t N>
typename std::enable_if<!std::is_floating_point<T>::value, void>::type
test_fma(const std::string&, const T*, const T*, const T*,
         const vec<T, N>&, const vec<T, N>&, const vec<T, N>&);

//---------------------------------------------------------------------------
// 逐元素算子对拍

//---------------------------------------------------------------------------

template<typename T, size_t N>
void test_elementwise(const std::string& label) {
    tst::rng r(0x1234567u + N * 31u + sizeof(T) * 7u);

    T a[N], b[N], c[N];
    for (size_t i = 0; i < N; ++i) {
        a[i] = make_val<T>(r);
        b[i] = make_val<T>(r);
        c[i] = make_val<T>(r);
        if (b[i] == T(0)) b[i] = T(3);   // 避免除零
    }

    const vec<T, N> va = vec<T, N>::load(a);
    const vec<T, N> vb = vec<T, N>::load(b);
    const vec<T, N> vc = vec<T, N>::load(c);

    DIFF_BIN("add", va + vb, add);
    DIFF_BIN("sub", va - vb, sub);
    DIFF_BIN("mul", va * vb, mul);
    DIFF_BIN("div", va / vb, div);
    DIFF_BIN("min", va.min_with(vb), vmin);
    DIFF_BIN("max", va.max_with(vb), vmax);
    DIFF_UN ("neg", -va, neg);
    DIFF_UN ("abs", va.abs_value(), vabs);

    test_fma<T, N>(label, a, b, c, va, vb, vc);

    // 整数专属
    test_bitwise<T, N>(label, a, b, va, vb);

    // 比较
    TST_CHECK(va == vec<T, N>::load(a));
    TST_CHECK(va != vb);

    // 归约：min/max 精确；sum 只对浮点且只比相对误差
    TST_CHECK(va.min_value() == oracle::reduce_min<T, N>(a));
    TST_CHECK(va.max_value() == oracle::reduce_max<T, N>(a));

    test_reduce_sum<T, N>(label, a, va);
}

// 整数按位：用 SFINAE 让浮点在编译期直接跳过
template<typename T, size_t N>
inline typename std::enable_if<std::is_integral<T>::value, void>::type
test_bitwise(const std::string& label, const T* a, const T* b,
             const vec<T, N>& va, const vec<T, N>& vb) {
    DIFF_BIN("bit_and", va.bit_and_with(vb), bit_and);
    DIFF_BIN("bit_or",  va.bit_or_with(vb),  bit_or);
    DIFF_BIN("bit_xor", va.bit_xor_with(vb), bit_xor);
    DIFF_UN ("bit_not", va.bit_not_value(),  bit_not);
}

template<typename T, size_t N>
inline typename std::enable_if<std::is_floating_point<T>::value, void>::type
test_bitwise(const std::string&, const T*, const T*, const vec<T, N>&, const vec<T, N>&) {}

// fma：只对浮点，和 std::fma 一样是单次舍入
template<typename T, size_t N>
inline typename std::enable_if<std::is_floating_point<T>::value, void>::type
test_fma(const std::string& label, const T* a, const T* b, const T* c,
         const vec<T, N>& va, const vec<T, N>& vb, const vec<T, N>& vc) {
    T got[N]; T want[N];
    va.fma(vb, vc).store(got);
    oracle::fma<T, N>(a, b, c, want);
    ++tst::checks();
    if (!same_bits<T, N>(got, want))
        tst::report(__FILE__, __LINE__, label + " -> fma");
}

template<typename T, size_t N>
inline typename std::enable_if<!std::is_floating_point<T>::value, void>::type
test_fma(const std::string&, const T*, const T*, const T*,
         const vec<T, N>&, const vec<T, N>&, const vec<T, N>&) {}

// 归约求和：浮点用相对误差
template<typename T, size_t N>
inline typename std::enable_if<std::is_floating_point<T>::value, void>::type
test_reduce_sum(const std::string& label, const T* a, const vec<T, N>& va) {
    const T want = oracle::reduce_sum<T, N>(a);
    const T got  = va.sum();
    ++tst::checks();
    if (!tst::close_rel(float(got), float(want), 1e-5f))
        tst::report(__FILE__, __LINE__, label + " -> sum");
}

template<typename T, size_t N>
inline typename std::enable_if<std::is_integral<T>::value, void>::type
test_reduce_sum(const std::string&, const T*, const vec<T, N>&) {}

//---------------------------------------------------------------------------
// 转换算子对拍
//---------------------------------------------------------------------------

void test_conversions() {
    const char* tag = "conversions";

    // float -> int：round-to-nearest, ties-to-even
    // 旧版 NEON 在这里用 vcvtq 截断，2.6 会得到 2
    {
        const float src[4] = { 2.6f, -2.6f, 2.5f, 3.5f };
        const vec<float, 4> v = vec<float, 4>::load(src);
        const vec<int32_t, 4> n = convert_to_int<int32_t>(v);
        ++tst::checks();
        if (!(n[0] == 3 && n[1] == -3 && n[2] == 2 && n[3] == 4))
            tst::report(__FILE__, __LINE__,
                        std::string(tag) + " -> float->int32 舍入（ties-to-even）");
    }

    // int32 -> float
    {
        const int32_t src[4] = { 1, -2, 1000000, -1000000 };
        const vec<float, 4> f = convert_to_float(vec<int32_t, 4>::load(src));
        ++tst::checks();
        if (!(f[0] == 1.0f && f[1] == -2.0f && f[2] == 1000000.0f && f[3] == -1000000.0f))
            tst::report(__FILE__, __LINE__, std::string(tag) + " -> int32->float");
    }

    // 扩宽：int8 x16 -> int16 x16
    {
        tst::rng r(99);
        int8_t src[16];
        for (size_t i = 0; i < 16; ++i) src[i] = make_val<int8_t>(r);
        int16_t got[16], want[16];
        convert_widen(vec<int8_t, 16>::load(src)).store(got);
        oracle::convert<int16_t, int8_t, 16>(src, want);
        ++tst::checks();
        if (!same_bits<int16_t, 16>(got, want))
            tst::report(__FILE__, __LINE__, std::string(tag) + " -> widen int8->int16");
    }

    // 收窄（截断）：int32 x4 -> int16 x4，含溢出值
    {
        const int32_t src[4] = { 100000, -100000, 300, -300 };
        int16_t got[4], want[4];
        convert_narrow(vec<int32_t, 4>::load(src)).store(got);
        oracle::convert<int16_t, int32_t, 4>(src, want);
        ++tst::checks();
        if (!same_bits<int16_t, 4>(got, want))
            tst::report(__FILE__, __LINE__, std::string(tag) + " -> narrow int32->int16");
    }

    // 饱和收窄：int16 x8 -> int8 x8
    {
        tst::rng r(7);
        int16_t src[8];
        for (size_t i = 0; i < 8; ++i) src[i] = int16_t(r.range(-1000, 1000));
        int8_t got[8], want[8];
        convert_narrow_sat(vec<int16_t, 8>::load(src)).store(got);
        oracle::convert_sat<int8_t, int16_t, 8>(src, want);
        ++tst::checks();
        if (!same_bits<int8_t, 8>(got, want))
            tst::report(__FILE__, __LINE__, std::string(tag) + " -> narrow_sat int16->int8");
    }
}

//---------------------------------------------------------------------------
// 前端行为
//---------------------------------------------------------------------------

void test_frontend() {
    // 异型标量：旧版 vec4f + int 编译失败
    {
        vec<float, 4> v({ 1.f, 2.f, 3.f, 4.f });
        vec<float, 4> s = v + 1;          // int 标量
        vec<float, 4> t = 2 * v;          // 前置标量
        ++tst::checks();
        if (!(s[0] == 2.f && t[0] == 2.f))
            tst::report(__FILE__, __LINE__, "frontend -> 异型标量混合运算");
    }

    // 没有共享静态缓冲：两次 store 互不干扰
    {
        vec<float, 4> a({ 1.f, 1.f, 1.f, 1.f });
        vec<float, 4> b({ 2.f, 2.f, 2.f, 2.f });
        float x[4], y[4];
        a.store(x);
        b.store(y);
        ++tst::checks();
        if (!(x[0] == 1.f && y[0] == 2.f))
            tst::report(__FILE__, __LINE__, "frontend -> store 之间无别名");
    }

    // 原生宽度自省
    std::printf("  原生宽度自省: float4=%d float8=%d int32x4=%d int32x8=%d int8x16=%d int8x32=%d\n",
                int(vec<float, 4>::is_native), int(vec<float, 8>::is_native),
                int(vec<int32_t, 4>::is_native), int(vec<int32_t, 8>::is_native),
                int(vec<int8_t, 16>::is_native), int(vec<int8_t, 32>::is_native));
}

//---------------------------------------------------------------------------

int main() {
    test_elementwise<float, 4>("vec<float,4>");
    test_elementwise<float, 8>("vec<float,8>");
    test_elementwise<int32_t, 4>("vec<int32_t,4>");
    test_elementwise<int32_t, 8>("vec<int32_t,8>");
    test_elementwise<int16_t, 8>("vec<int16_t,8>");
    test_elementwise<int16_t, 16>("vec<int16_t,16>");
    test_elementwise<int8_t, 16>("vec<int8_t,16>");
    test_elementwise<int8_t, 32>("vec<int8_t,32>");
    test_elementwise<uint8_t, 16>("vec<uint8_t,16>");
    test_elementwise<uint8_t, 32>("vec<uint8_t,32>");

    test_conversions();
    test_frontend();

    return tst::summarize("tiny_simd 对拍测试");
}
