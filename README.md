# Feather SIMD

**A SIMD abstraction reference implementation — and an honest measurement of what it costs.**

[English](README.md) | [中文](README_zh.md)

---

This is **not** a high-performance vector library. If you want one, use
[xsimd](https://github.com/xtensor-stack/xsimd) or
[Google Highway](https://github.com/google/highway) — they are mature, far more complete,
and a solo project will not beat them.

What this is: a small, readable, bit-exactly tested implementation of a `vec<T,N>` abstraction,
shipped together with the benchmarks that answer one question:

> **Is wrapping SIMD in a template actually worth it?**

The answer, measured on an Apple M4 Max with Apple clang 17 ([full numbers](BENCHMARKS.md)):

| Workload | Result | Verdict |
|---|---|---|
| Elementwise `add` / `fma` | **1.19x** (ARM) / **0.95x** (x86) | Don't use a library for this |
| `dot` under strict IEEE | **3.5x** (ARM) / **9.4x** (x86) | The one real win |
| Same `dot` with `-ffast-math` | **0.37x** (ARM) / **0.31x** (x86) | The win *reverses* |
| Fused `float→int8` quantize | **1.59x** | Real, but only when fused |
| The same quantize via `vec<T,N>` | **0.48x** | The abstraction *costs* you 2x |

The short version:

> The value of `vec<T,N>` is not "it uses SIMD". It is "where the compiler is *forbidden*
> by language semantics to optimize, you did it instead". As soon as the compiler is allowed
> to do the same thing, the hand-written version is often slower.

---

## What this is / what it isn't

| It is | It is not |
|---|---|
| ~1000 lines, one header, zero dependencies | The fastest option |
| Any `(T,N)` combination compiles — missing fast paths fall back, they never fail to build | Complete: no mask/`select`, no fp16 |
| Every operator differentially tested against an independent scalar oracle | A drop-in for OpenCV / Eigen / xsimd |
| Ships benchmarks that say where it *loses* | A project with a roadmap |

This is the second design (`v2`). The first one was a 4400-line, three-backend library with
819 hand-written backend functions and 83 passing tests — while carrying five correctness bugs
that nobody caught, because the tests checked that the code agreed with itself rather than
that the results were right. [`DESIGN.md`](DESIGN.md) documents all five, and what replaced them.

---

## Quick start

**A single header** (no clone, no submodule, no build system):

```bash
curl -O https://raw.githubusercontent.com/FdyCN/claude-tiny-engine/main/single_include/tiny_simd.hpp
```

```cpp
#include "tiny_simd.hpp"
using namespace tiny_simd;

vec4f a({ 1.f, 2.f, 3.f, 4.f });
vec4f b({ 5.f, 6.f, 7.f, 8.f });

vec4f c = a + b * 2.f;      // compiles to fadd/fmla on the target
float d = dot(a, b);
```

Platform selection is automatic inside the header (`__aarch64__` → NEON, `__AVX2__` → AVX2,
anything else → a portable scalar fallback). There is **no `-DTINY_SIMD_*` to set.**
Override with `-DTINY_SIMD_NO_NEON`, `-DTINY_SIMD_NO_AVX2`, or `-DTINY_SIMD_FORCE_SCALAR`.

**As a CMake subdirectory:**

```cmake
add_subdirectory(claude-tiny-engine)
target_link_libraries(your_target PRIVATE tiny_simd)
```

---

## Architecture

Three layers, each with one job:

```
vec<T,N>              frontend: semantics only, no platform code
   ↓
kern<T,N>             operators: override what is worth accelerating, inherit the rest
   ↓
batch_policy<T,N>     primitives: 6 functions, decides the register type
                      zero / set1 / load / store / get
```

The whole point is in the last line: **only six primitives per platform.**
Everything else is derived, so:

| You want to | You write |
|---|---|
| Add a native register (e.g. `float16x8`) | one `batch_policy` specialization — 6 functions |
| Add an operator | one function in `kern_fallback` — works on every platform |
| Accelerate one operator on one platform | one function in `kern<T,N>` |
| Support a new width | **zero lines** — it falls back automatically |

The property that matters most: **no `(T,N)` combination can fail to compile.**
A missing native register means "correct but slow", not "undefined template `backend_ops`".

---

## Known inconsistencies

We do not claim bit-exact results across platforms everywhere, because that would be false.
[`DESIGN.md` §3](DESIGN.md) lists every case. The short version:

- **Reductions** differ in the last bits — floating-point addition is not associative.
- **`min`/`max` with NaN**, and **`abs(-0.0)`**, differ between hardware and the scalar path.
- **`-ffast-math`** makes the whole comparison meaningless; nothing is guaranteed there.
- **Native width is platform-dependent.** `vec<int8_t,16>` is one instruction on NEON and
  16 scalar steps on AVX2. Same code, 8x apart, no warning from the compiler.

That last one is not a bug to fix; it is the structural cost of the design.

---

## Build, test, benchmark

Requires a C++11 compiler. No dependencies.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Five tests run:

1. `diff_test` — every operator vs an independent scalar oracle, bit-exact
2. `diff_test_fallback` — the same suite with every fast path disabled
3. `bench` — the benchmark table
4. `fused_quantize` — the fused-kernel comparison
5. `single_header_check` — the generated single header compiles standalone

CI runs all of it on six targets: Linux x86 (gcc/clang), Linux arm64 (gcc/clang),
macOS arm64, Windows MSVC.

---

## Repository layout

```
core/base.hpp            the three layers + vec<T,N>
core/neon.hpp            NEON primitive + operator specializations (211 lines)
core/avx2.hpp            AVX2 primitive + operator specializations (217 lines)
core/tiny_simd.hpp       entry point + platform detection
single_include/          generated single header (scripts/amalgamate.py)
test/oracle.hpp          independent scalar reference — shares no code with the implementation
test/diff_test.cpp       differential test
test/bench.cpp           benchmarks
example/fused_quantize.cpp   why fusing beats the abstraction
DESIGN.md                architecture, the five v1 bugs, every known inconsistency
BENCHMARKS.md            all measurements and how to reproduce them
```

## License

MIT. See [LICENSE](LICENSE).
