# Feather SIMD

**一份 SIMD 抽象的参考实现，以及关于它代价的诚实测量。**

[English](README.md) | [中文](README_zh.md)

---

这不是一个高性能向量库。想要那个，请用 [xsimd](https://github.com/xtensor-stack/xsimd) 或
[Google Highway](https://github.com/google/highway)——它们成熟、完整，单人项目打不过。

这是一份**小而可读、逐位对拍过**的 `vec<T,N>` 抽象实现，连同回答一个问题的基准测试：

> **用模板把 SIMD 包起来，到底值不值得？**

在 Apple M4 Max + Apple clang 17 上实测（[完整数据](BENCHMARKS.md)）：

| 工作负载 | 结果 | 结论 |
|---|---|---|
| 逐元素 `add` / `fma` | **1.19x**（ARM）/ **0.95x**（x86） | 别为这个用库 |
| 严格 IEEE 下的 `dot` | **3.5x**（ARM）/ **9.4x**（x86） | 唯一真正的收益 |
| 同一个 `dot` 加 `-ffast-math` | **0.37x**（ARM）/ **0.31x**（x86） | 收益**反转** |
| 融合的 `float→int8` 量化 | **1.59x** | 真实，但前提是融合 |
| 同一量化改用 `vec<T,N>` 写 | **0.48x** | 抽象让你**慢一倍** |

一句话：

> `vec<T,N>` 的价值不在"它用了 SIMD"，而在"在编译器被语言语义禁止优化的地方，你替它做了"。
> 一旦编译器获准自己做同样的事，手写版本往往更慢。

---

## 这份实现是什么 / 不是什么

| 是 | 不是 |
|---|---|
| 约 1000 行，单头文件，零依赖 | 最快的方案 |
| 任意 `(T,N)` 都能编译——缺快路径就回退，永远不编译失败 | 完整：没有 mask/`select`，没有 fp16 |
| 每个算子都和**独立**标量 oracle 逐位对拍 | OpenCV / Eigen / xsimd 的替代品 |
| 附带说明它**在哪里输**的基准 | 有路线图的项目 |

这是第二代（v2）。第一代是 4400 行、三个后端、819 个手写后端函数、83 个通过的测试——
同时带着 5 个正确性 bug 没人发现，因为那套测试验的是"代码和自己是否自洽"，
不是"结果是否正确"。[`DESIGN.md`](DESIGN.md) 记录了全部五条，以及它们被什么替代。

---

## 快速开始

**一个头文件**（不用 clone、不用 submodule、不用构建系统）：

```bash
curl -O https://raw.githubusercontent.com/FdyCN/claude-tiny-engine/main/single_include/tiny_simd.hpp
```

```cpp
#include "tiny_simd.hpp"
using namespace tiny_simd;

vec4f a({ 1.f, 2.f, 3.f, 4.f });
vec4f b({ 5.f, 6.f, 7.f, 8.f });

vec4f c = a + b * 2.f;      // 目标平台上编成 fadd/fmla
float d = dot(a, b);
```

平台选择在头文件内部完成（`__aarch64__` → NEON，`__AVX2__` → AVX2，其余 → 可移植标量回退）。
**不需要设置任何 `-DTINY_SIMD_*` 宏。** 想覆盖时用 `-DTINY_SIMD_NO_NEON`、
`-DTINY_SIMD_NO_AVX2` 或 `-DTINY_SIMD_FORCE_SCALAR`。

**作为 CMake 子目录：**

```cmake
add_subdirectory(claude-tiny-engine)
target_link_libraries(your_target PRIVATE tiny_simd)
```

---

## 架构

三层，每层一个职责：

```
vec<T,N>              前端：只有语义，没有平台代码
   ↓
kern<T,N>             算子层：值得加速的覆盖掉，其余继承
   ↓
batch_policy<T,N>     原语层：6 个函数，决定寄存器类型
                      zero / set1 / load / store / get
```

全部要点在最后一行：**每个平台只有六个原语。** 其余都是派生的，所以：

| 你想做 | 需要写 |
|---|---|
| 新增一种原生寄存器（如 `float16x8`） | 1 个 `batch_policy` 特化，6 个函数 |
| 新增一个算子 | `kern_fallback` 里 1 个函数，对全部平台生效 |
| 在某个平台上加速某个算子 | `kern<T,N>` 里 1 个函数 |
| 支持一个新宽度 | **0 行**，自动回退 |

最重要的性质：**任何 `(T,N)` 组合都不可能编译失败。**
没有原生寄存器意味着"正确但慢"，而不是 `undefined template 'backend_ops'`。

---

## 已知不一致

我们**不**宣称所有平台逐位一致，因为那是假的。[`DESIGN.md` 第 3 节](DESIGN.md) 列了全部情形，简单说：

- **归约**末位会不同——浮点加法不满足结合律。
- **`min`/`max` 遇 NaN**、**`abs(-0.0)`**，硬件和标量路径行为不同。
- **`-ffast-math`** 下这个比较没有意义，什么都不保证。
- **原生宽度依平台而定。** `vec<int8_t,16>` 在 NEON 上是一条指令，在 AVX2 上是 16 次标量。
  同样的代码，8 倍差距，编译器不提醒你。

最后一条不是待修的 bug，是这个设计的结构性成本。

---

## 构建、测试、基准

需要 C++11 编译器，没有其它依赖。

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

共五个测试：

1. `diff_test` —— 每个算子对独立标量 oracle 逐位比对
2. `diff_test_fallback` —— 关闭全部快路径后，同一套测试必须一样通过
3. `bench` —— 基准表
4. `fused_quantize` —— 融合 kernel 对照
5. `single_header_check` —— 生成的单头文件能独立编译

CI 覆盖六个目标：Linux x86（gcc/clang）、Linux arm64（gcc/clang）、macOS arm64、Windows MSVC。

---

## 目录

```
core/base.hpp            三层骨架 + vec<T,N>
core/neon.hpp            NEON 原语与算子特化（211 行）
core/avx2.hpp            AVX2 原语与算子特化（217 行）
core/tiny_simd.hpp       入口 + 平台检测
single_include/          生成的单头文件（scripts/amalgamate.py）
test/oracle.hpp          独立标量参考实现——和被测实现不共享任何代码
test/diff_test.cpp       对拍测试
test/bench.cpp           基准
example/fused_quantize.cpp   为什么融合能赢过抽象
DESIGN.md                架构、v1 的五个 bug、全部已知不一致
BENCHMARKS.md            所有实测数据与复现方式
```

## 许可

MIT，见 [LICENSE](LICENSE)。
