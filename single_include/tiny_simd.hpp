/*
 * Feather SIMD — 单头文件版本（自动生成，请勿直接编辑）
 *
 * 由 scripts/amalgamate.py 从 core/ 合并而来。
 * 源码里改，这里不要改。
 */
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

/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_BASE_HPP
#define TINY_SIMD_BASE_HPP

//=============================================================================
// 骨架：所有平台共用
//
// 这份文件只定义三件事：
//
//   1. batch_policy<T,N>  —— (元素类型, 宽度) 到"寄存器类型 + 6 个原语"的映射
//                            主模板永远等于通用数组，所以任何组合都能用
//   2. kern_fallback<T,N> —— 所有算子的通用实现（用上面 6 个原语写）
//   3. vec<T,N>           —— 前端，只负责把算子转发给 kern
//
// 平台头文件（neon.hpp / avx2.hpp）只做两件事：
//   特化 batch_policy<T,N> 换掉寄存器类型，特化 kern<T,N> 覆盖掉值得加速的算子。
//
// 关键：未被覆盖的算子自动继承通用实现，**永远不会编译失败**。
//=============================================================================

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <initializer_list>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <limits>

#define TINY_SIMD_VERSION_MAJOR 2
#define TINY_SIMD_VERSION_MINOR 0
#define TINY_SIMD_VERSION_PATCH 0

namespace tiny_simd {

//=============================================================================
// 1. 通用寄存器
//=============================================================================

// 一个 N 个元素的数组。没有原生寄存器可用时，它就是"寄存器"。
// 刻意不加 alignas：通用回退只需要正确，不需要对齐语义。
template<typename T, size_t N>
struct box {
    T v[N];
};

//=============================================================================
// 2. batch_policy<T,N> —— 主模板：通用数组 + 6 个原语
//=============================================================================
//
// 原语只有 6 个。所有算子都从这 6 个派生，所以平台头文件想新增一种
// 原生寄存器，只需要提供这 6 个函数，不需要重写任何算子。

template<typename T, size_t N>
struct batch_policy {
    using reg = box<T, N>;
    static constexpr size_t size = N;

    static reg zero() {
        reg r;
        for (size_t i = 0; i < N; ++i) r.v[i] = T(0);
        return r;
    }
    static reg set1(T s) {
        reg r;
        for (size_t i = 0; i < N; ++i) r.v[i] = s;
        return r;
    }
    static reg load(const T* p) {
        reg r;
        for (size_t i = 0; i < N; ++i) r.v[i] = p[i];
        return r;
    }
    static void store(T* p, const reg& r) {
        for (size_t i = 0; i < N; ++i) p[i] = r.v[i];
    }
    static T get(const reg& r, size_t i) { return r.v[i]; }
};

//=============================================================================
// 3. kern_fallback<T,N> —— 所有算子的通用实现
//=============================================================================
//
// 每个算子都写成"取出两个数组 → 逐元素算 → 装回寄存器"。
// 它一定是对的（因为它就是标量语义本身），性能交给平台快路径。

template<typename T, size_t N>
struct kern_fallback {
    using policy = batch_policy<T, N>;
    using reg = typename policy::reg;

    //-- 内部辅助：把二元 / 一元操作写成一行 -----------------------------------
    template<typename F>
    static reg zip(reg a, reg b, F f) {
        T x[N], y[N];
        policy::store(x, a);
        policy::store(y, b);
        for (size_t i = 0; i < N; ++i) x[i] = f(x[i], y[i]);
        return policy::load(x);
    }
    template<typename F>
    static reg map(reg a, F f) {
        T x[N];
        policy::store(x, a);
        for (size_t i = 0; i < N; ++i) x[i] = f(x[i]);
        return policy::load(x);
    }

    //-- 基本算术 -------------------------------------------------------------
    static reg add(reg a, reg b) { return zip(a, b, [](T x, T y) { return T(x + y); }); }
    static reg sub(reg a, reg b) { return zip(a, b, [](T x, T y) { return T(x - y); }); }
    static reg mul(reg a, reg b) { return zip(a, b, [](T x, T y) { return T(x * y); }); }
    static reg div(reg a, reg b) { return zip(a, b, [](T x, T y) { return T(x / y); }); }
    static reg neg(reg a)        { return map(a,       [](T x)       { return T(-x); }); }

    template<typename U = T>
    static typename std::enable_if<std::is_floating_point<U>::value, reg>::type
    fma(reg a, reg b, reg c) {
        T x[N], y[N], z[N];
        policy::store(x, a); policy::store(y, b); policy::store(z, c);
        for (size_t i = 0; i < N; ++i) x[i] = T(std::fma(x[i], y[i], z[i]));
        return policy::load(x);
    }

    //-- 比较与选择 -----------------------------------------------------------
    static reg min(reg a, reg b) { return zip(a, b, [](T x, T y) { return x < y ? x : y; }); }
    static reg max(reg a, reg b) { return zip(a, b, [](T x, T y) { return x > y ? x : y; }); }
    static reg abs(reg a)        { return map(a,       [](T x)       { return T(x < T(0) ? -x : x); }); }

    // 整体相等（不是逐 lane 掩码——本实现不提供掩码类型，见 DESIGN.md）
    static bool equal(reg a, reg b) {
        T x[N], y[N];
        policy::store(x, a);
        policy::store(y, b);
        for (size_t i = 0; i < N; ++i)
            if (x[i] != y[i]) return false;
        return true;
    }

    //-- 按位（仅整数）--------------------------------------------------------
    static reg bit_and(reg a, reg b) {
        static_assert(std::is_integral<T>::value, "bit_and 需要整数元素类型");
        return zip(a, b, [](T x, T y) { return T(x & y); });
    }
    static reg bit_or(reg a, reg b) {
        static_assert(std::is_integral<T>::value, "bit_or 需要整数元素类型");
        return zip(a, b, [](T x, T y) { return T(x | y); });
    }
    static reg bit_xor(reg a, reg b) {
        static_assert(std::is_integral<T>::value, "bit_xor 需要整数元素类型");
        return zip(a, b, [](T x, T y) { return T(x ^ y); });
    }
    static reg bit_not(reg a) {
        static_assert(std::is_integral<T>::value, "bit_not 需要整数元素类型");
        return map(a, [](T x) { return T(~x); });
    }
    static reg shift_left(reg a, int n) {
        static_assert(std::is_integral<T>::value, "shift_left 需要整数元素类型");
        return map(a, [n](T x) { return T(x << n); });
    }
    static reg shift_right(reg a, int n) {
        static_assert(std::is_integral<T>::value, "shift_right 需要整数元素类型");
        return map(a, [n](T x) { return T(x >> n); });
    }

    //-- 归约 ---------------------------------------------------------------
    // 归约是 SIMD 最容易赢的地方（vaddvq 一条指令 vs N-1 次加法），
    // 但大 N、单次调用的场景里它占的时间比例很低。见 BENCHMARKS.md。
    static T reduce_sum(reg a) {
        static_assert(std::is_floating_point<T>::value,
                      "reduce_sum 只对浮点提供：整数求和需要更宽的累加器，本实现不收录");
        T x[N];
        policy::store(x, a);
        T s = T(0);
        for (size_t i = 0; i < N; ++i) s = T(s + x[i]);
        return s;
    }
    static T reduce_min(reg a) {
        T x[N];
        policy::store(x, a);
        T m = x[0];
        for (size_t i = 1; i < N; ++i) m = x[i] < m ? x[i] : m;
        return m;
    }
    static T reduce_max(reg a) {
        T x[N];
        policy::store(x, a);
        T m = x[0];
        for (size_t i = 1; i < N; ++i) m = x[i] > m ? x[i] : m;
        return m;
    }
};

//=============================================================================
// 4. kern<T,N> —— 平台头文件在这里做全特化并继承 kern_fallback
//=============================================================================
//
// 默认 = 完全走通用实现。
// neon.hpp / avx2.hpp 里会写：
//     template<> struct kern<float,4> : kern_fallback<float,4> {
//         static reg add(reg a, reg b) { return vaddq_f32(a, b); }
//     };
// 没覆盖的算子仍然继承通用实现，所以永远不会出现"这个后端不支持这个算子"。
//
// 之所以用类模板 + 继承、而不是函数重载：类模板特化的可见性在实例化点决定，
// 所以平台头文件可以放在 base.hpp 之后；函数重载则必须在定义点之前可见。

template<typename T, size_t N>
struct kern : kern_fallback<T, N> {};

//=============================================================================
// 5. 前端 vec<T,N>
//=============================================================================

template<typename T, size_t N>
class vec {
    static_assert(N > 0, "vec<T,N> 的 N 必须大于 0");
    static_assert(std::is_arithmetic<T>::value,
                  "vec<T,N> 只接受算术类型（本实现不支持 fp16，原因见 DESIGN.md）");
    static_assert(N <= 64, "参考实现把上限定在 64 个元素，再大请直接写循环");

    using policy = batch_policy<T, N>;
    using reg_type = typename policy::reg;
    using ops = kern<T, N>;

    reg_type r_;

    explicit vec(reg_type r) : r_(r) {}

public:
    using value_type = T;
    static constexpr size_t size_value = N;
    // 编译器能否把这个宽度映射到一条原生寄存器指令
    static constexpr bool is_native = !std::is_same<reg_type, box<T, N>>::value;

    //-- 构造 ---------------------------------------------------------------
    vec() : r_(policy::zero()) {}
    explicit vec(T s) : r_(policy::set1(s)) {}
    vec(std::initializer_list<T> init) : r_(policy::zero()) {
        assert(init.size() == N && "初始化列表长度必须等于 N");
        T tmp[N];
        size_t i = 0;
        for (typename std::initializer_list<T>::const_iterator it = init.begin();
             it != init.end() && i < N; ++it, ++i)
            tmp[i] = *it;
        for (; i < N; ++i) tmp[i] = T(0);
        r_ = policy::load(tmp);
    }

    //-- 载入 / 落盘 --------------------------------------------------------
    static vec load(const T* p) { return vec(policy::load(p)); }
    void store(T* p) const { policy::store(p, r_); }
    T operator[](size_t i) const { return policy::get(r_, i); }

    // 取代旧版的 data()：没有共享静态缓冲，必须由调用方提供目标缓冲
    void to_array(T (&out)[N]) const { policy::store(out, r_); }

    //-- 算术 ---------------------------------------------------------------
    vec operator+(const vec& o) const { return vec(ops::add(r_, o.r_)); }
    vec operator-(const vec& o) const { return vec(ops::sub(r_, o.r_)); }
    vec operator*(const vec& o) const { return vec(ops::mul(r_, o.r_)); }
    vec operator/(const vec& o) const { return vec(ops::div(r_, o.r_)); }
    vec operator-() const             { return vec(ops::neg(r_)); }

    vec& operator+=(const vec& o) { r_ = ops::add(r_, o.r_); return *this; }
    vec& operator-=(const vec& o) { r_ = ops::sub(r_, o.r_); return *this; }
    vec& operator*=(const vec& o) { r_ = ops::mul(r_, o.r_); return *this; }
    vec& operator/=(const vec& o) { r_ = ops::div(r_, o.r_); return *this; }

    vec fma(const vec& b, const vec& c) const { return vec(ops::fma(r_, b.r_, c.r_)); }

    //-- 比较与选择 ---------------------------------------------------------
    bool operator==(const vec& o) const { return ops::equal(r_, o.r_); }
    bool operator!=(const vec& o) const { return !(*this == o); }

    vec min_with(const vec& o) const { return vec(ops::min(r_, o.r_)); }
    vec max_with(const vec& o) const { return vec(ops::max(r_, o.r_)); }
    vec abs_value() const            { return vec(ops::abs(r_)); }

    //-- 按位（仅整数）------------------------------------------------------
    // 用成员函数而不是 operator&，是为了让"这是整数专用"在调用处一眼可见。
    vec bit_and_with(const vec& o) const { return vec(ops::bit_and(r_, o.r_)); }
    vec bit_or_with(const vec& o)  const { return vec(ops::bit_or(r_, o.r_)); }
    vec bit_xor_with(const vec& o) const { return vec(ops::bit_xor(r_, o.r_)); }
    vec bit_not_value() const            { return vec(ops::bit_not(r_)); }
    vec shifted_left(int n) const        { return vec(ops::shift_left(r_, n)); }
    vec shifted_right(int n) const       { return vec(ops::shift_right(r_, n)); }

    //-- 归约 ---------------------------------------------------------------
    T sum() const     { return ops::reduce_sum(r_); }
    T min_value() const { return ops::reduce_min(r_); }
    T max_value() const { return ops::reduce_max(r_); }
};

// C++11 里 constexpr 静态成员被 ODR-use 时需要类外定义
template<typename T, size_t N> constexpr size_t vec<T, N>::size_value;
template<typename T, size_t N> constexpr bool vec<T, N>::is_native;

//=============================================================================
// 6. 标量混合运算
//=============================================================================
//
// 单独写模板（而不是靠隐式转换），是为了让 v + 1 这种写法成立。
// 旧版这里把 T 和标量类型绑在一起，导致 vec4f + int 编译失败。

template<typename T, size_t N, typename S>
inline typename std::enable_if<std::is_arithmetic<S>::value, vec<T, N> >::type
operator+(const vec<T, N>& v, S s) { return v + vec<T, N>(T(s)); }

template<typename T, size_t N, typename S>
inline typename std::enable_if<std::is_arithmetic<S>::value, vec<T, N> >::type
operator+(S s, const vec<T, N>& v) { return vec<T, N>(T(s)) + v; }

template<typename T, size_t N, typename S>
inline typename std::enable_if<std::is_arithmetic<S>::value, vec<T, N> >::type
operator-(const vec<T, N>& v, S s) { return v - vec<T, N>(T(s)); }

template<typename T, size_t N, typename S>
inline typename std::enable_if<std::is_arithmetic<S>::value, vec<T, N> >::type
operator*(const vec<T, N>& v, S s) { return v * vec<T, N>(T(s)); }

template<typename T, size_t N, typename S>
inline typename std::enable_if<std::is_arithmetic<S>::value, vec<T, N> >::type
operator*(S s, const vec<T, N>& v) { return vec<T, N>(T(s)) * v; }

template<typename T, size_t N, typename S>
inline typename std::enable_if<std::is_arithmetic<S>::value, vec<T, N> >::type
operator/(const vec<T, N>& v, S s) { return v / vec<T, N>(T(s)); }

//=============================================================================
// 7. 建立在抽象之上的数学函数（用来示范"组合"能不能成立）
//=============================================================================

template<typename T, size_t N>
inline T dot(const vec<T, N>& a, const vec<T, N>& b) {
    return (a * b).sum();
}

template<typename T, size_t N>
inline T length_squared(const vec<T, N>& v) { return dot(v, v); }

template<typename T, size_t N>
inline T length(const vec<T, N>& v) { return std::sqrt(length_squared(v)); }

//=============================================================================
// 8. 类型转换
//=============================================================================
//
// 转换故意实现成通用的：它们逐元素语义简单，性能瓶颈不在算术上。
// 真正能赢编译器 2.9x 的量化需要把 clamp/舍入/打包融合成一条流水线，
// 而那种融合恰恰是 vec<T,N> 表达不了的——见 example/fused_quantize.cpp。
//
// 舍入语义：round-to-nearest, ties-to-even（IEEE 默认，也是 NEON vcvtn 的语义）

template<typename T> struct widen_type;
template<> struct widen_type<int8_t>   { using type = int16_t; };
template<> struct widen_type<uint8_t>  { using type = uint16_t; };
template<> struct widen_type<int16_t>  { using type = int32_t; };
template<> struct widen_type<uint16_t> { using type = uint32_t; };
template<> struct widen_type<int32_t>  { using type = int64_t; };
template<> struct widen_type<uint32_t> { using type = uint64_t; };

template<typename T> struct narrow_type;
template<> struct narrow_type<int16_t>  { using type = int8_t; };
template<> struct narrow_type<uint16_t> { using type = uint8_t; };
template<> struct narrow_type<int32_t>  { using type = int16_t; };
template<> struct narrow_type<uint32_t> { using type = uint16_t; };
template<> struct narrow_type<int64_t>  { using type = int32_t; };
template<> struct narrow_type<uint64_t> { using type = uint32_t; };

// 整数 -> float
template<typename Tint, size_t N>
inline vec<float, N> convert_to_float(const vec<Tint, N>& v) {
    static_assert(std::is_integral<Tint>::value, "convert_to_float 的源类型必须是整数");
    Tint src[N];
    v.store(src);
    float dst[N];
    for (size_t i = 0; i < N; ++i) dst[i] = float(src[i]);
    return vec<float, N>::load(dst);
}

// float -> 整数（round-to-nearest-even，越界是未定义行为，和 C++ 一致）
template<typename Tout, typename Tf, size_t N>
inline vec<Tout, N> convert_to_int(const vec<Tf, N>& v) {
    static_assert(std::is_integral<Tout>::value, "convert_to_int 的目标类型必须是整数");
    static_assert(std::is_floating_point<Tf>::value, "convert_to_int 的源类型必须是浮点");
    Tf src[N];
    v.store(src);
    Tout dst[N];
    for (size_t i = 0; i < N; ++i) dst[i] = Tout(std::nearbyint(src[i]));
    return vec<Tout, N>::load(dst);
}

// 扩宽：元素位宽翻倍，lane 数不变
template<typename T, size_t N>
inline vec<typename widen_type<T>::type, N> convert_widen(const vec<T, N>& v) {
    static_assert(sizeof(T) < 8, "64 位整数不能再扩宽");
    using To = typename widen_type<T>::type;
    T src[N];
    v.store(src);
    To dst[N];
    for (size_t i = 0; i < N; ++i) dst[i] = To(src[i]);
    return vec<To, N>::load(dst);
}

// 收窄：截断（可能溢出，和 C++ 的 static_cast 一致）
template<typename T, size_t N>
inline vec<typename narrow_type<T>::type, N> convert_narrow(const vec<T, N>& v) {
    static_assert(sizeof(T) > 1, "8 位整数不能再收窄");
    using To = typename narrow_type<T>::type;
    T src[N];
    v.store(src);
    To dst[N];
    for (size_t i = 0; i < N; ++i) dst[i] = To(src[i]);
    return vec<To, N>::load(dst);
}

// 饱和收窄：超出目标范围的值被夹住
template<typename T, size_t N>
inline vec<typename narrow_type<T>::type, N> convert_narrow_sat(const vec<T, N>& v) {
    static_assert(sizeof(T) > 1, "8 位整数不能再收窄");
    using To = typename narrow_type<T>::type;
    const T lo = T(std::numeric_limits<To>::min());
    const T hi = T(std::numeric_limits<To>::max());
    T src[N];
    v.store(src);
    To dst[N];
    for (size_t i = 0; i < N; ++i) {
        T x = src[i];
        if (x < lo) x = lo;
        if (x > hi) x = hi;
        dst[i] = To(x);
    }
    return vec<To, N>::load(dst);
}

//=============================================================================
// 9. 常用别名
//=============================================================================
//
// 只给一组"够用"的名字，不再像旧版那样列出 20 个。
// 想知道某个宽度在你的平台上是不是原生的：vec<T,N>::is_native。

using vec2f  = vec<float, 2>;
using vec4f  = vec<float, 4>;
using vec8f  = vec<float, 8>;

using vec4i  = vec<int32_t, 4>;
using vec8i  = vec<int32_t, 8>;

using vec8s  = vec<int16_t, 8>;
using vec16s = vec<int16_t, 16>;

using vec16b  = vec<int8_t, 16>;
using vec32b  = vec<int8_t, 32>;

using vec16ub = vec<uint8_t, 16>;
using vec32ub = vec<uint8_t, 32>;

} // namespace tiny_simd

#endif // TINY_SIMD_BASE_HPP

/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_NEON_HPP
#define TINY_SIMD_NEON_HPP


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

/*
 * Copyright (c) 2025 FdyCN
 *
 * Distributed under MIT license.
 * See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
 */

#ifndef TINY_SIMD_AVX2_HPP
#define TINY_SIMD_AVX2_HPP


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


#endif // TINY_SIMD_HPP
