# -*- coding: utf-8 -*-
"""字段中英对照自检（`src/equity_selection/multifactor/config/field_labels.py` + `result_tables` 读写闭环）。

跑法：`python test/equity_selection/multifactor/test_field_labels.py`（`test/` 下不放 `__init__.py`）。

覆盖：字典唯一性 / 双向可逆 / 幂等 / 因子 id 与空索引列豁免 /
`write_csv_file` 落盘中文 + `read_csv_file` 读回英文 / `usecols` 中英两种结果目录都能读。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd

from equity_selection.multifactor.config import field_labels as fl
from equity_selection.multifactor.config import result_tables as rt


def _unique_case() -> None:
    """中文表头必须唯一且不等于英文键，否则反翻译不可逆。"""
    assert len(set(fl.LABELS.values())) == len(fl.LABELS), "中文表头有重复"
    assert len(fl.CN2EN) == len(fl.LABELS), "反查表条目数不符"
    for en, zh in fl.LABELS.items():
        assert en != zh, (en, zh)
        assert not any(ch in zh for ch in ",\r\n"), (en, zh)
    print(f"  字典：{len(fl.LABELS)} 条，中文表头唯一")


def _roundtrip_case() -> None:
    """英文 df → 中文 df → 英文 df，列序与内容一致；两个方向都幂等。"""
    cols = ["factor_id", "ic_mean", "icir", "train_annual_return", "win_rate", "nav"]
    df = pd.DataFrame({c: [1.0] for c in cols})
    zh = fl.to_zh(df)
    assert list(zh.columns) == [fl.LABELS[c] for c in cols], zh.columns.tolist()
    back = fl.to_en(zh)
    assert list(back.columns) == cols, back.columns.tolist()
    assert list(fl.to_zh(zh).columns) == list(zh.columns), "to_zh 不幂等"
    assert list(fl.to_en(df).columns) == cols, "to_en 对英文表不是恒等"
    print("  双向：中英互转可逆且幂等")


def _exempt_case() -> None:
    """因子 id 与空索引名不翻译；未登记的新列原样通过（不报错、不乱改名）。"""
    df = pd.DataFrame(columns=["alpha016", "roe", "", "brand_new_field"])
    out = fl.to_zh(df)
    assert list(out.columns) == ["alpha016", "roe", "", "brand_new_field"], out.columns.tolist()
    assert fl.en("alpha016") == "alpha016"
    assert fl.zh("") == ""
    print("  豁免：因子 id / 空索引列 / 未登记列均原样保留")


def _io_case(root: str) -> None:
    """落盘中文表头，读回英文字段；`usecols` 按英文给，中英两种文件都能读。"""
    p = os.path.join(root, "nav_x.csv")
    df = pd.DataFrame({"nav": [1.0, 1.1]}, index=pd.Index(["20200102", "20200103"], name=""))
    rt.write_csv_file(p, df, index=True)
    head = pd.read_csv(p).columns.tolist()
    assert "净值" in head and "nav" not in head, head
    back = rt.read_csv_file(p, index_col=0)
    assert list(back.columns) == ["nav"], back.columns.tolist()
    assert [str(i) for i in back.index] == ["20200102", "20200103"]

    # usecols：中文表内部换成中文列名再去读
    sub = pd.DataFrame({"weight_schema": ["equal"], "date": ["20200102"], "weight": [0.5]})
    p2 = os.path.join(root, "composite_weights_ts.csv")
    rt.write_csv_file(p2, sub, index=False)
    got = rt.read_csv_file(p2, usecols=["weight_schema", "date", "weight"])
    assert list(got.columns) == ["weight_schema", "date", "weight"], got.columns.tolist()
    assert float(got["weight"].iloc[0]) == 0.5

    # 旧结果目录（未迁移的英文表头）照样能读，且 usecols 仍是英文
    p3 = os.path.join(root, "legacy_weights_ts.csv")
    sub.to_csv(p3, index=False, encoding="utf-8-sig")
    old = rt.read_csv_file(p3, usecols=["weight_schema", "weight"])
    assert list(old.columns) == ["weight_schema", "weight"], old.columns.tolist()
    print("  IO：落盘中文 / 读回英文 / usecols 中英兼容")


def _self_test() -> None:
    _unique_case()
    _roundtrip_case()
    _exempt_case()
    with tempfile.TemporaryDirectory() as tmp:
        _io_case(tmp)
    print(f"[field_labels] self-test ok：{len(fl.LABELS)} 条字段映射可逆")


def main() -> int:
    _self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
