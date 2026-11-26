# -*- coding: utf-8 -*-
"""按频率分片读写层自检（`src/equity_selection/multifactor/config/result_tables.py`）。

跑法：`python test/equity_selection/multifactor/test_result_tables.py`（`test/` 下不放 `__init__.py`）。

覆盖：分片命名 / 宽表横向合并 / 长表纵向合并 / 频率解析 / 缺分片回落单表 / 取不到频率即报错 /
表头中文化后读回自动还原（2026-11-03 起落盘列名是中文，`read_frame` 翻回英文字段）。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd

from common.error.errors import FactorSpecError
from equity_selection.multifactor.config import artifacts as art
from equity_selection.multifactor.config import result_tables as rt


def _wide_case(root: str) -> None:
    """宽表：两频因子混排 → 分片后各自只保留自己的观测行 → 合并回去等价。"""
    days = ["20200103", "20200110", "20200117", "20200131", "20200430"]
    df = pd.DataFrame({
        "alpha016": [0.1, 0.2, np.nan, 0.3, np.nan],       # daily：逐日有值
        "roe": [np.nan, np.nan, np.nan, np.nan, 0.5],      # quarterly：只有季末
    }, index=pd.Index(days, name="date"))
    paths = rt.write_split(root, "ic_series.csv", df)
    assert len(paths) == 2, f"应写出 2 个分片，实际 {len(paths)}：{paths}"
    assert {os.path.basename(p) for p in paths} == {
        "3_1_ic_series_daily.csv", "3_1_ic_series_quarterly.csv"}, paths

    dl = pd.read_csv(os.path.join(root, "s3_single_filter", "3_1_ic_series_daily.csv"),
                     index_col=0)
    assert dl.index.name == "date", "分片应保留原索引名"
    assert list(dl.columns) == ["alpha016"], dl.columns.tolist()
    assert len(dl) == 3, f"daily 分片应已裁掉全空行，实际 {len(dl)} 行"

    back = rt.read_frame(root, "ic_series.csv")
    assert list(back.columns) == ["alpha016", "roe"], back.columns.tolist()
    # 宽表索引由 pandas 默认解析（纯数字日期会变 int，与旧 `read_csv(index_col=0)` 行为一致）
    assert [str(i) for i in back.index] == ["20200103", "20200110", "20200131", "20200430"], \
        back.index.tolist()
    # 合并回去 = 原表裁掉「全频率都无观测」的空行
    for col in ("alpha016", "roe"):
        want = df[col].dropna()
        got = back[col].dropna()
        assert [str(i) for i in got.index] == [str(i) for i in want.index], (col, got.index)
        assert np.allclose(got.to_numpy(dtype=float), want.to_numpy(dtype=float)), col


def _long_case(root: str) -> None:
    """长表：一行一因子 → 纵向合并后行数/列/内容一致（按注册表频率分片）。

    因子库当前只有 daily / quarterly 两类原生频率（monthly 随宏观大类于 2026-11-05 下线），
    故示例只有 2 片。⚠️ `split_frame` 对长表**以注册表频率为准**（`judged_freq` 列只作辅助），
    所以这里的 factor_id 必须是库内真实存在的 id。
    """
    df = pd.DataFrame({
        "factor_id": ["alpha016", "ret_1w", "roe"],
        "judged_freq": ["daily", "daily", "quarterly"],
        "ic_mean": [0.08, 0.07, 0.03],
        "pass": [True, True, False],
    })
    paths = rt.write_split(root, "screen_ic_summary.csv", df)
    assert len(paths) == 2, paths
    back = rt.read_frame(root, "screen_ic_summary.csv")
    assert len(back) == 3, len(back)
    assert set(back.columns) == set(df.columns), back.columns.tolist()
    assert set(back["factor_id"]) == set(df["factor_id"])
    # 分片文件名带编号前缀与频率后缀
    assert all(os.path.basename(p).startswith("3_1_screen_ic_summary_") for p in paths), paths


def _no_fallback_case(root: str) -> None:
    """分片全缺 → 必须报错（**不回落单表**：结果根必须是当前布局）。"""
    p = art.write_path(root, "screen_stability_screened.csv")
    pd.DataFrame({"factor_id": ["ret_1w"], "pass": [True]}).to_csv(
        p, index=False, encoding="utf-8-sig")
    try:
        rt.read_frame(root, "screen_stability_screened.csv")
    except SystemExit:
        return
    raise SystemExit("[result_tables] 单表兜底未删除（分片缺失必须报错）")


def _unknown_freq_case() -> None:
    """频率取不到必须报错，不能静默塞进某个分片。

    2026-11-07 起业务失败统一抛 `QuantError` 族（这里是 `FactorSpecError`），不再是
    `SystemExit`；断言同时要求异常文案**点名该 factor id**（否则到底哪个因子错了不知道）。
    """
    try:
        rt.freq_of_factor("no_such_factor_xyz")
    except FactorSpecError as e:
        assert "no_such_factor_xyz" in str(e), f"报错应点名因子 id，实际 {e}"
        return
    raise SystemExit("[result_tables] 未知因子未报错（必须 fail-fast）")


def _empty_case(root: str) -> None:
    """空表也要把四个频率的空分片写出来（否则下游找不到文件），且表头已中文化。"""
    empty = pd.DataFrame(columns=["factor_id", "judged_freq", "pass"])
    paths = rt.write_split(root, "screen_stratify_screened.csv", empty)
    assert len(paths) == len(rt.FREQ_ORDER), paths
    for p in paths:
        assert os.path.exists(p), p
        cols = pd.read_csv(p).columns
        assert "因子ID" in cols, p            # 落盘即中文（`field_labels.to_zh`）
        assert "factor_id" not in cols, p
        # 读回还原成英文字段，代码里照用
        assert "factor_id" in rt.read_csv_file(p).columns, p


def _self_test() -> None:
    _unknown_freq_case()
    with tempfile.TemporaryDirectory() as tmp:
        _wide_case(os.path.join(tmp, "wide"))
        _long_case(os.path.join(tmp, "long"))
        _no_fallback_case(os.path.join(tmp, "nofallback"))
        _empty_case(os.path.join(tmp, "empty"))
    print(f"[result_tables] self-test ok：{len(rt.SPLIT_BY_FREQ)} 张长表 + "
          f"{len(rt.WIDE_BY_FREQ)} 张宽表按 {rt.FREQ_ORDER} 分片")


def main() -> int:
    _self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
