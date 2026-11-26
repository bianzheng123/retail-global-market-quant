# -*- coding: utf-8 -*-
"""assets：前端图表库（lightweight-charts）的内嵌资源（中立层）。

为什么内嵌而不是相对路径引用：报告落盘目录层级不固定（`experiment/<名>/doc/`、
`experiment/_dev/<实验>/doc/`、`predict/...`），相对路径无法稳定解析；内嵌后
每份 HTML 增约 160 KB，换来「离线双击即可打开、可缩放拖拽」。

缺文件时 `SystemExit` 并给出期望路径——不做静默降级（图表消失比报错更难发现）。
"""
from __future__ import annotations

import os
from functools import lru_cache

#: 库文件（仓库内唯一一份，与 assets.py 同目录；勿复制到别处）
JS_NAME = "lightweight-charts.standalone.production.js"
#: 版本标记：升级库文件时这里必须同步，否则内嵌会在启动时被拦下
VERSION_MARK = "Lightweight Charts"


def library_path() -> str:
    """`src/rendering/html/<JS_NAME>` 的绝对路径（随包存放：唯一消费方就是本包）。"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), JS_NAME)


@lru_cache(maxsize=1)
def _read() -> str:
    path = library_path()
    if not os.path.exists(path):
        raise SystemExit(
            f"[rendering.html] 缺少图表库：{path}\n"
            "  报告需要 src/rendering/html/lightweight-charts.standalone.production.js（v4.x）。\n"
            "  修复：从仓库恢复该文件（git checkout -- src/rendering/html/），或重新下载 "
            "https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js")
    with open(path, encoding="utf-8") as file_handle:
        js = file_handle.read()
    if VERSION_MARK not in js:
        raise SystemExit(
            f"[rendering.html] {path} 不像 lightweight-charts 发行文件（未找到标记 {VERSION_MARK!r}）。\n"
            "  若确实升级了库版本，请同步 src/rendering/html/assets.py::VERSION_MARK。")
    # 关键：内嵌脚本里的 </script> 会提前闭合标签，必须转义
    return js.replace("</script>", "<\\/script>")


def inline_script() -> str:
    """完整 `<script>…</script>` 片段（已转义，可直接放进 HTML）。"""
    return "<script>" + _read() + "</script>"


__all__ = ["JS_NAME", "VERSION_MARK", "library_path", "inline_script"]
