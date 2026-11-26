# -*- coding: utf-8 -*-
"""统一因子库的**装载与契约**自检（直跑脚本，不进 pytest）。

跑法：`python test/factor_library/test_catalog.py`

断言：
  1. 真身装载成功，每个 id 两侧至少一块非 None，双形态集合非空；
  2. 少一个必填字段 / 多一个未知字段都报错（`FactorDecl` 是 11 字段的冻结 dataclass）；
  3. `category` 与文件名主干不一致 → 报错；
  4. `equity=None` 只能出现在 `timing/` 子目录；
  5. 双形态但公式未下沉（不在 `common.factor_operator.factors.FORMULAS`）→ 报错；
  6. 同一 id 出现在两份文件 → 报「全局唯一」；
  7. 真身文件都是合法 Python 且能被 catalog 装载。
"""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.factor_operator.dual_form import catalog  # noqa: E402

_ENTRY = '''\
from common.factor_operator.dual_form.decl import EquitySpec, FactorDecl, TimingSpec

FACTS = {{
    {fid!r}: FactorDecl(
        id={fid!r}, category={category!r}, name="测试因子",
        lookback_days=5, inputs=("kline",),
        fn=lambda ctx: ctx["close"],
        equity={equity}, timing={timing}),
}}
'''

_EQUITY = "EquitySpec()"
_TIMING = "TimingSpec(category='momentum', params={'window': 14})"


class _TempConfig:
    """临时 `QUANT_CONFIG_DIR`：写一份最小 factor_library 并清缓存。"""

    def __init__(self) -> None:
        self.root = tempfile.mkdtemp(prefix="factor_lib_")
        self._old = os.environ.get("QUANT_CONFIG_DIR")

    def __enter__(self):
        os.environ["QUANT_CONFIG_DIR"] = self.root
        from common.util import params as _params
        _params._read_plain.cache_clear()
        catalog.reset_cache()
        return self

    def __exit__(self, *exc):
        if self._old is None:
            os.environ.pop("QUANT_CONFIG_DIR", None)
        else:
            os.environ["QUANT_CONFIG_DIR"] = self._old
        from common.util import params as _params
        _params._read_plain.cache_clear()
        catalog.reset_cache()

    def write(self, name: str, text: str, *, subdir: str = "") -> None:
        directory = os.path.join(self.root, "factor_library", subdir)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            handle.write(textwrap.dedent(text))


def _entry(fid: str, category: str, equity: str = _EQUITY, timing: str = "None") -> str:
    return _ENTRY.format(fid=fid, category=category, equity=equity, timing=timing)


def _expect_raise(action, want: str, what: str) -> None:
    try:
        action()
    except (SystemExit, TypeError, Exception) as exc:  # noqa: BLE001 - 统一收集
        assert want in str(exc), f"{what}: 报错文案不含 {want!r}（实际：{exc}）"
        return
    raise AssertionError(f"{what}: 应当报错而没有")


def _real_library() -> None:
    catalog.reset_cache()
    rows = catalog.load(force=True)
    assert rows, "因子库为空：config/factor_library 至少要有 1 份子类模块"
    for fid, row in rows.items():
        assert row.equity_selection is not None or row.timing is not None, fid
    dual = set(catalog.dual_ids())
    assert dual, "双形态集合不能为空"
    assert dual <= set(catalog.equity_ids()) & set(catalog.timing_ids())
    equity_only = set(catalog.equity_ids()) - dual
    timing_only = set(catalog.timing_ids()) - dual
    assert not (equity_only & timing_only), "两侧都非 None 就必须进 dual_ids（口径不一致）"
    print(f"[catalog] 真身 {len(rows)} 条：选股 {len(catalog.equity_ids())} / "
          f"择时 {len(catalog.timing_ids())} / 双形态 {len(dual)}")


def _field_contract() -> None:
    with _TempConfig() as temp:
        text = _entry("kline_only", "momentum").replace(
            'name="测试因子",\n        ', "")
        temp.write("momentum.py", text)
        _expect_raise(lambda: catalog.load(force=True), "name", "少一个必填字段 name")
    with _TempConfig() as temp:
        text = _entry("kline_only", "momentum").replace(
            'equity=EquitySpec()', 'equity=EquitySpec(), direction=1')
        temp.write("momentum.py", text)
        _expect_raise(lambda: catalog.load(force=True), "direction", "多一个未知字段 direction")


def _category_mismatch() -> None:
    with _TempConfig() as temp:
        temp.write("momentum.py", _entry("kline_only", "volatility"))
        _expect_raise(lambda: catalog.load(force=True), "必须等于文件名主干",
                      "category 与文件名不符")


def _equity_null_outside_timing_dir() -> None:
    with _TempConfig() as temp:
        text = _entry("kdj", "momentum", equity="None", timing=_TIMING)
        temp.write("momentum.py", text)
        _expect_raise(lambda: catalog.load(force=True), "只允许出现在 timing/",
                      "根目录写 equity=None")


def _dual_requires_sunk_formula() -> None:
    with _TempConfig() as temp:
        temp.write("momentum.py",
                   _entry("rank_fake", "momentum", equity=_EQUITY, timing=_TIMING))
        _expect_raise(lambda: catalog.load(force=True), "公式必须下沉", "双形态但未下沉")


def _duplicate_id() -> None:
    with _TempConfig() as temp:
        temp.write("momentum.py", _entry("dup", "momentum"))
        temp.write("volatility.py", _entry("dup", "volatility"))
        _expect_raise(lambda: catalog.load(force=True), "id 全局唯一", "同一 id 两份文件")


def _real_files_valid() -> None:
    import py_compile

    root = os.path.join(os.path.dirname(_SRC), "config", "factor_library")
    count = 0
    for directory, _, files in os.walk(root):
        for name in sorted(files):
            if not name.endswith(".py") or name.startswith("_"):
                continue
            py_compile.compile(os.path.join(directory, name), doraise=True)
            count += 1
    assert count >= 20, f"factor_library 下只有 {count} 份因子模块"
    print(f"[catalog] 因子模块语法通过（{count} 份）")


def main() -> int:
    _real_library()
    _field_contract()
    _category_mismatch()
    _equity_null_outside_timing_dir()
    _dual_requires_sunk_formula()
    _duplicate_id()
    _real_files_valid()
    print("[catalog] 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
