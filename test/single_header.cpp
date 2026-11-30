// 只包含单头文件版本，不碰 core/ —— 验证"复制一个文件就能用"是真的
#include "tiny_simd.hpp"

int main() {
    tiny_simd::vec4f a({ 1.f, 2.f, 3.f, 4.f });
    const tiny_simd::vec4f c = a + 1;
    const bool ok = (c[0] == 2.f) && (a.sum() == 10.f);
    return ok ? 0 : 1;
}
