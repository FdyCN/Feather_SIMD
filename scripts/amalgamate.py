#!/usr/bin/env python3
"""把 core/ 里的多个头文件合并成 single_include/tiny_simd.hpp。

单头文件是"只引一个头就能用"的字面含义：不用 clone、不用 submodule、
不用改 include 路径，复制一个文件即可。
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORE = ROOT / "core"
OUT = ROOT / "single_include" / "tiny_simd.hpp"

MODULES = ["base.hpp", "neon.hpp", "avx2.hpp"]

BANNER = """/*
 * Feather SIMD — 单头文件版本（自动生成，请勿直接编辑）
 *
 * 由 scripts/amalgamate.py 从 core/ 合并而来。
 * 源码里改，这里不要改。
 */
"""


def strip_local_includes(text: str) -> str:
    return re.sub(r'^#include "(?:base|neon|avx2)\.hpp"\s*$', "", text, flags=re.MULTILINE)


def main() -> int:
    entry = (CORE / "tiny_simd.hpp").read_text(encoding="utf-8")
    entry = entry.replace("/*\n * Copyright", BANNER + "/*\n * Copyright", 1)

    for name in MODULES:
        marker = '#include "%s"' % name
        if marker not in entry:
            print("找不到 %s 的 include 位置" % marker, file=sys.stderr)
            return 1
        body = strip_local_includes((CORE / name).read_text(encoding="utf-8"))
        entry = entry.replace(marker, body)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(entry, encoding="utf-8")
    print("已生成 %s (%d 行)" % (OUT.relative_to(ROOT), entry.count("\n") + 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
