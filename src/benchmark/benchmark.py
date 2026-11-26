# -*- coding: utf-8 -*-
"""benchmark/benchmark：**基准与对照**（取对照序列 + 造自建指数）。

📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR:benchmark/benchmark.py

实现在 `registry.py`（注册表 / 主对照）、`custom/build.py`（自建指数落盘）、
`custom/members.py`（成分池），本类是**唯一对外门面**：回测取超额、建池取基准池、
报告画对照曲线都从这里进。
"""
from __future__ import annotations

from typing import Any

from common.error.errors import ConfigError
from benchmark import registry as registry_mod


class Benchmarks:
    """基准：**取对照序列 + 造自建指数（含基准池）**。

    职责
    ----
    ① 取用：按 key 取已注册基准（→ `registry.py::get`）
    ② 造池：自建指数的成分池（→ `custom/build.py::build_benchmark`、`custom/members.py`）
    ③ 主对照：该市场默认用哪个基准（→ `registry.py::resolve_primary_benchmark`，只用于打印与缺省）

    输入输出
        `get(key)` → `Index` 序列对象；`build_benchmark(name)` → `{市场: 落盘路径}`；
        阈值真身在 `config/benchmark/{official_index.yaml,custom/*.yaml}`。

    谁调用它
        `Backtesting.evaluate()`（超额）、`MultifactorManager.prepare()` 的建池步骤（基准池）、
        `IndexStrategy`（它就是「持有一条基准指数」的对照基线本身）、`Rendering`（画对照曲线）。

    明确不做什么
        不做择时（`TimingManager` / `TimingStrategy` 独立能力，由回测/推理组合）、不选股、
        不 import 任何策略包（基准是各策略的被依赖方，不能反向要策略的东西）。
    """

    def get(self, key: str) -> Any:
        """按 key 取基准序列对象；未登记直接报错，不回退到别的基准。

        输入：`key` = 基准短名（`smallFreeCapLiq` / `smallCap` / `index:000300.SH` …，见
        `registry.benchmark_keys()`）。
        输出：`benchmark.index.Index`（取价 / 取收益的唯一对象）。
        禁止：未登记时静默换成「主对照」——超额算错不会报错，只会得出错误结论。
        """
        index_spec = registry_mod.get(str(key))
        if index_spec is None:
            raise ConfigError(
                f"[benchmark] 未登记的基准 {key!r}；可选 {list(registry_mod.benchmark_keys())}")
        return index_spec

    def build_benchmark(self, name: str) -> Any:
        """按 `config/benchmark/custom/<name>.yaml` 造自建指数（含成分池）并落盘。

        输入：`name` = 自建指数名（缺省用配置里的 key）。
        输出：`{市场: 落盘路径}`（成分快照与指数序列）。
        禁止：在报告里临时改指数定义（定义真身在 `config/benchmark/`）。
        """
        from benchmark.custom import build as build_mod

        return build_mod.build_benchmark(str(name))

    def __str__(self) -> str:
        """一行可读摘要：可用基准数 · 主对照 · A 股自建池数。"""
        keys = list(registry_mod.benchmark_keys())
        primary = (registry_mod.resolve_primary_benchmark(market="cn")
                   if registry_mod.primary_benchmark_default("cn") else "")
        us_primary = (registry_mod.resolve_primary_benchmark(market="us")
                      if registry_mod.primary_benchmark_default("us") else "")
        custom = [k for k in keys if ":" not in k and k in registry_mod._custom_keys()]
        return (f"Benchmarks · 可用 {len(keys)} · 主对照 cn={primary or '—'}/us={us_primary or '—'}"
                f" · 自建池 {len(custom)}")


__all__ = ["Benchmarks"]
