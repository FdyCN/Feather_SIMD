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
