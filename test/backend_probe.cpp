// 编译期断言：确认 CI 真的测到了它以为在测的后端。
//
// 没有这个，一个坏掉的平台检测可以让 CI 全绿而实际什么都没测到——
// 这正是 v1 的问题之一（CI 是 x86，作者本机是 ARM，两边永远互相看不见）。
#include "core/tiny_simd.hpp"

#if defined(EXPECT_NEON) && !defined(TINY_SIMD_NEON)
#  error "CI 预期 NEON 后端生效，但它没有被启用（平台检测坏了）"
#endif

#if defined(EXPECT_AVX2) && !defined(TINY_SIMD_AVX2)
#  error "CI 预期 AVX2 后端生效，但它没有被启用（缺少 -mavx2 / /arch:AVX2）"
#endif

#if defined(EXPECT_FALLBACK) && (defined(TINY_SIMD_NEON) || defined(TINY_SIMD_AVX2))
#  error "CI 预期走通用回退，但某个原生后端被启用了"
#endif

#if !defined(EXPECT_NEON) && !defined(EXPECT_AVX2) && !defined(EXPECT_FALLBACK)
#  error "这个目标必须声明期望的后端：-DEXPECT_NEON / -DEXPECT_AVX2 / -DEXPECT_FALLBACK"
#endif

int main() {
#if defined(TINY_SIMD_NEON)
    return 0;   // NEON
#elif defined(TINY_SIMD_AVX2)
    return 0;   // AVX2
#else
    return 0;   // 通用回退
#endif
}
