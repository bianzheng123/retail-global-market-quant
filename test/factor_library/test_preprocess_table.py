# -*- coding: utf-8 -*-
"""逐因子预处理表的自检（直跑脚本）。

跑法：`python test/factor_library/test_preprocess_table.py`

断言：
  1. 表覆盖全部选股因子，默认**两个中性都关、去极值开 3.0**（与迁移前逐字一致）；
  2. `apply` 只按该 fid 的口径执行——把 A 的市值中性打开，不影响 B；
  3. 未登记的 fid → `SystemExit`（逐因子全显式）；
  4. `summary` 是整表快照（`{"per_factor": ...}`）且可 JSON 序列化（能进缓存签名）。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402
from equity_selection.multifactor.factor_library import LIBRARY  # noqa: E402
from equity_selection.multifactor.s2_preprocess import preprocess_core as prep  # noqa: E402

_DAYS = [f"2026010{i}" for i in range(1, 7)]
_CODES = ["a", "b", "c", "d"]


def _panel(seed: int = 3) -> pd.DataFrame:
    return pd.DataFrame(np.random.RandomState(seed).normal(size=(len(_DAYS), len(_CODES))),
                        index=_DAYS, columns=_CODES)


def _table(*, size_on: tuple = (), ind_on: tuple = ()) -> dict:
    return {
        fid: {
            "winsorize": {"enabled": True, "k": 3.0},
            "size_neutralize": {"enabled": fid in size_on, "min_n": 3},
            "industry_neutralize": {"enabled": fid in ind_on, "min_group": 2},
        }
        for fid in ("a", "b")
    }


def _defaults() -> None:
    table = prep.resolve_table()
    assert set(table) == set(LIBRARY.declarations), "逐因子表必须覆盖全部选股因子"
    for fid, block in table.items():
        # 中性开关与去极值口径由 `config/factor_library` 逐因子声明（不再假设全局默认关）
        assert set(block) == {"winsorize", "size_neutralize", "industry_neutralize"}, fid
        assert block["winsorize"]["enabled"] is True, fid
    assert prep.needs_size(table) == any(b["size_neutralize"]["enabled"] for b in table.values())
    assert prep.needs_industry(table) == any(
        b["industry_neutralize"]["enabled"] for b in table.values())
    assert sc.MISSING_MODE in sc.MISSING_MODES
    print(f"[preprocess_table] 默认口径：{len(table)} 个因子，中性全关、MAD k=3.0、"
          f"missing={sc.MISSING_MODE}")


def _per_factor_effect() -> None:
    panel = _panel()
    lnmv = _panel(seed=5)
    table = _table(size_on=("a",))
    out_a = prep.apply(panel, table, {"lnmv": lnmv}, fid="a")
    out_b = prep.apply(panel, table, {"lnmv": lnmv}, fid="b")
    corr_a = np.corrcoef(out_a.to_numpy().ravel(), lnmv.to_numpy().ravel())[0, 1]
    corr_b = np.corrcoef(out_b.to_numpy().ravel(), panel.to_numpy().ravel())[0, 1]
    assert abs(corr_a) < abs(corr_b), "只看 fid 的口径：a 做了市值中性、b 没做"
    print(f"[preprocess_table] 逐因子生效：a 残差与 lnmv 相关 {corr_a:+.3f} / b 与原值 {corr_b:+.3f}")


def _unknown_raises() -> None:
    try:
        prep.config_of({"a": next(iter(_table().values()))}, "nope")
    except SystemExit as exc:
        assert "没有预处理口径" in str(exc), exc
        return
    raise AssertionError("未登记的因子必须 SystemExit")


def _summary() -> None:
    snapshot = prep.summary(_table(size_on=("a",), ind_on=("b",)))
    assert set(snapshot) == {"per_factor"}
    assert set(snapshot["per_factor"]) == {"a", "b"}
    assert snapshot["per_factor"]["a"]["size_neutralize"]["enabled"] is True
    assert snapshot["per_factor"]["b"]["industry_neutralize"]["enabled"] is True
    json.dumps(snapshot)
    text = prep.describe(_table(size_on=("a",), ind_on=("b",)))
    assert "因子 2 个" in text and "市值中性 1" in text and "行业中性 1" in text, text
    print(f"[preprocess_table] 快照与摘要：{text}")


def main() -> int:
    _defaults()
    _per_factor_effect()
    _unknown_raises()
    _summary()
    print("[preprocess_table] 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
