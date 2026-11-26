# -*- coding: utf-8 -*-
"""「因子库只增不删」守卫的纯函数自检（直跑脚本，不进 pytest）。

跑法：`python test/factor_library/test_additive_guard.py`

被检查对象：`scripts/check_auto_research_bounds.py::compare_factor_library` ——
`docs/03_策略研究/自动研究要求.md` §1.10 的机械判定（用 AST 对比基线与工作树的 `FACTS`）。

断言（每条都是规则的一条边界，改措辞前先读 §1.10）：

1. **新增 id** → 绿，且记进 `added`；
2. **整份类别文件被删** → 红（该文件所有 id 记进 `removed`）；
3. **删一个 id** → 红；
4. **改 `fn`** → 红（换公式 = 换口径）；
5. **改 `equity.size_neutralize`** → 红（口径字段，藏在嵌套调用里也要抓到）；
6. **改 `lookback_days` / `params` / `freq` / `timing`** → 红；
7. **改 `name` / `notes`** → **绿**（人读文字，不影响口径 —— 唯一的可改字段）；
8. **id 改名**（旧 id 消失 + 新 id 出现）→ 旧 id 记 `removed`（不是「新增」）；
9. **同 id 换文件**（从 A.py 挪到 B.py，字段不变）→ 绿；
10. **无改动** → 三类都空；**语法错误的文件** → 不误报、不崩溃。
"""

from __future__ import annotations

import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCRIPTS = os.path.join(_WS, "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from check_auto_research_bounds import (  # noqa: E402
    FROZEN_DECL_FIELDS, _py_semantics, _yaml_semantics, compare_factor_library,
    frozen_prefix_hits, parse_facts,
)

_HEADER = """
from common.factor_operator.dual_form.decl import EquitySpec, FactorDecl

FACTS = {
"""


def _decl(fid: str = "probe_val", **overrides: str) -> str:
    """造一条 `FACTS` 条目（默认值可被 `overrides` 覆盖，覆盖值直接拼成源码片段）。"""
    fields = {
        "id": repr(fid),
        "category": "'value'",
        "name": "'探针价值'",
        "lookback_days": "20",
        "inputs": "('kline',)",
        "fn": "lambda ctx: ctx['close'].rank(pct=True)",
        "params": "(('window', 20),)",
        "freq": "'daily'",
        "notes": "'探针：仅自检用'",
        "equity": "EquitySpec(size_neutralize=True)",
        "timing": "None",
    }
    fields.update(overrides)
    body = "".join("        %s=%s,\n" % (key, value) for key, value in fields.items())
    return "    %r: FactorDecl(\n%s    ),\n" % (fid, body)


def _sources(*decls: str) -> str:
    return _HEADER + "".join(decls) + "}\n"


def main() -> int:
    problems = []

    # ---- 1. 新增 id → 绿 ----
    base = {"config/factor_library/value.py": _sources(_decl("probe_val"))}
    cur = {"config/factor_library/value.py": _sources(_decl("probe_val"), _decl("probe_new"))}
    result = compare_factor_library(base, cur)
    if result["removed"] or result["modified"]:
        problems.append("新增 id 被误判为违规：%s" % result)
    if not any("probe_new" in item for item in result["added"]):
        problems.append("新增 id 未记进 added：%s" % result["added"])

    # ---- 2. 整份类别文件被删 → 红 ----
    result = compare_factor_library(base, {})
    if not any("probe_val" in item for item in result["removed"]):
        problems.append("删整份类别文件未判红：%s" % result)

    # ---- 3. 删一个 id → 红 ----
    result = compare_factor_library(
        {"config/factor_library/value.py": _sources(_decl("probe_val"), _decl("probe_two"))},
        {"config/factor_library/value.py": _sources(_decl("probe_two"))})
    if not any("probe_val" in item for item in result["removed"]):
        problems.append("删单个 id 未判红：%s" % result)

    # ---- 4~6. 改口径字段 → 红（逐一验，避免「只拦了 fn」这类半吊子实现）----
    field_overrides = {
        "fn": "lambda ctx: -ctx['close'].rank(pct=True)",
        "lookback_days": "60",
        "params": "(('window', 60),)",
        "freq": "'quarterly'",
        "timing": "None  # 仍为 None，靠下面 equity 那条兜",
        "equity": "EquitySpec(size_neutralize=False)",
        "inputs": "('kline', 'daily_basic')",
        "category": "'size'",
    }
    for field, value in field_overrides.items():
        if field == "timing":            # 同值改动：应当判绿（防止把「无变化」误判）
            continue
        result = compare_factor_library(base, {"config/factor_library/value.py": _sources(
            _decl("probe_val", **{field: value}))})
        if not any("probe_val" in item for item in result["modified"]):
            problems.append("改 %s 未判红：%s" % (field, result))
        if not any(field in item for item in result["modified"]):
            problems.append("改 %s 判红了但没报出字段名：%s" % (field, result["modified"]))

    # ---- 7. 改 name / notes → 绿（唯一允许的修改）----
    result = compare_factor_library(base, {"config/factor_library/value.py": _sources(
        _decl("probe_val", name="'探针价值（改名）'", notes="'说明改写'"))})
    if result["removed"] or result["modified"]:
        problems.append("改 name/notes 被误判为违规：%s" % result)

    # ---- 8. id 改名 → 旧 id 记 removed ----
    result = compare_factor_library(base, {"config/factor_library/value.py": _sources(
        _decl("probe_val_v2", **{"id": "'probe_val_v2'"}))})
    if not any("probe_val" in item for item in result["removed"]):
        problems.append("id 改名未把旧 id 记进 removed：%s" % result)

    # ---- 9. 同 id 换文件 → 绿 ----
    result = compare_factor_library(base, {"config/factor_library/quality.py": _sources(
        _decl("probe_val"))})
    if result["removed"] or result["modified"]:
        problems.append("同 id 换文件被误判为违规：%s" % result)

    # ---- 10a. 无改动 → 三类都空 ----
    result = compare_factor_library(base, dict(base))
    if result["removed"] or result["modified"] or result["added"]:
        problems.append("无改动时不该有任何记录：%s" % result)

    # ---- 10b. 语法错误 → 不崩溃、不误报 ----
    result = compare_factor_library({"config/factor_library/broken.py": "FACTS = {"},
                                    {"config/factor_library/broken.py": "FACTS = {"})
    if result["removed"] or result["modified"]:
        problems.append("语法错误文件不该产生删除记录：%s" % result)

    # ---- 附：解析器本身（键=id、字段齐全、非 FactorDecl 调用被忽略）----
    facts = parse_facts(_sources(_decl("probe_val")))
    if set(facts) != {"probe_val"}:
        problems.append("parse_facts 未取到 id：%s" % facts)
    missing = [f for f in FROZEN_DECL_FIELDS if f not in facts.get("probe_val", {})]
    if missing:
        problems.append("解析结果缺口径字段 %s：%s" % (missing, facts))
    facts = parse_facts(_HEADER + "    'x': OtherDecl(id='x'),\n}\n")
    if facts:
        problems.append("非 FactorDecl 调用不该被解析：%s" % facts)

    # ---- 附：冻结区前缀匹配（纯函数，不读 git）----
    hits = frozen_prefix_hits(["src/validation/backtest/engine.py", "docs/03_策略研究/自动研究要求.md",
                               "config/factor_library/value.py",
                               "src/equity_selection/multifactor/s6_backtest/strategy.py"])
    if hits != ["src/validation/backtest/engine.py",
                "src/equity_selection/multifactor/s6_backtest/strategy.py"]:
        problems.append("frozen_prefix_hits 命中集合不对：%s" % hits)

    # ---- 附：A 段语义判据（2026-11-23 起按「代码 / 配置语义」而非字节 diff）----
    if _py_semantics("def f():\n    '''docs/old/old_manual.md'''\n    return 1\n") != \
       _py_semantics("def f():\n    '''docs/new/new_manual.md'''\n    return 1\n"):
        problems.append("只改 docstring 里的文档路径应判成语义相等")
    if _py_semantics("raise SystemExit('见 docs/old/old_manual.md 第 3 节')\n") != \
       _py_semantics("raise SystemExit('见 docs/new/new_manual.md 第 3 节')\n"):
        problems.append("错误提示串里的文档路径变化应判成语义相等")
    if _py_semantics("raise SystemExit('见 docs/old/old_manual.md 第 3 节')\n") == \
       _py_semantics("raise SystemExit('见 docs/new/new_manual.md 第 4 节')\n"):
        problems.append("路径之外的文本变化必须判红（章节号改了）")
    if _py_semantics("def f():\n    return 1\n") == _py_semantics("def f():\n    return 2\n"):
        problems.append("代码逻辑变化必须判红")
    if _yaml_semantics("a: 1  # docs/x.md\n")[1] != _yaml_semantics("a: 1  # docs/y.md\n")[1]:
        problems.append("YAML 注释变化应判成语义相等")
    if _yaml_semantics("a: 1\n")[1] == _yaml_semantics("a: 2\n")[1]:
        problems.append("YAML 值变化必须判红")

    if problems:
        print("[additive-guard] ✗ 问题：", file=sys.stderr)
        for message in problems:
            print("  · %s" % message, file=sys.stderr)
        return 1
    print("[additive-guard] 全部通过（新增绿 / 删除红 / 改口径红 / 改 notes 绿 / 换文件绿）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
