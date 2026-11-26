# -*- coding: utf-8 -*-
"""自建指数「保形代理量价」自检 —— `aggregate_ohlcv` + `proxy_ohlcv_frame`。

跑法：`python test/benchmark/test_proxy_ohlcv.py`（纯合成数据：不读盘、不联网、不需要 GPU）

## 为什么有这个文件

2026-11-06 起自建指数（`smallFreeCapLiq` / `smallCap` / `*_etf`）不再只有 close：用全市场量价宽表
按当日成分聚合出「形状」，再映射到净值上（`index/core.py::proxy_ohlcv_frame`）。解锁
`dmi/adx/kdj/williams_r/cci/atr/range_pos/mfi/obv/pv_corr/volume_ratio` 的同时，有三条
数学契约必须锁死，否则因子会算出荒谬值而不报错：

1. **`close` 逐位不变**：它是「每日成分等权再平衡」的复利净值，同时是基准与超额分母，
   一旦被聚合计价替换，全部历史结论不可比；
2. **`high ≥ close ≥ low` 恒成立**：个股恒成立 + 等权均值保序，但 high/low 与 close 的
   有效样本集合可能不同（个别票某列缺数），所以实现里做了保序 clamp；
3. **成交量额是求和、不是均值**：`vol` / `amount` 是「成分总成交量额」，
   `volume_ratio` / `obv` / `mfi` 全部依赖这个口径。
"""
import os
import sys

import numpy as np
import pandas as pd

# 本文件在 test/benchmark/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from benchmark.returns import aggregate_ohlcv  # noqa: E402
from benchmark.index import proxy_ohlcv_frame  # noqa: E402

DAYS = ["20200102", "20200103", "20200106"]
A, B = "000001.SZ", "000002.SZ"


def _panel(cols) -> pd.DataFrame:
    return pd.DataFrame(cols, index=pd.Index(DAYS), dtype="float64")


def _panels() -> dict:
    """两只票 × 三天；B 在第二天缺数（模拟停牌/缺行情）。"""
    return {
        "open": _panel({A: [10.0, 11.0, 12.0], B: [20.0, np.nan, 22.0]}),
        "high": _panel({A: [11.0, 12.0, 13.0], B: [21.0, np.nan, 23.0]}),
        "low": _panel({A: [9.0, 10.0, 11.0], B: [19.0, np.nan, 21.0]}),
        "close": _panel({A: [10.5, 11.5, 12.5], B: [20.5, np.nan, 22.5]}),
        "vol": _panel({A: [100.0, 200.0, 300.0], B: [400.0, np.nan, 500.0]}),
        "amount": _panel({A: [1000.0, 2000.0, 3000.0], B: [4000.0, np.nan, 5000.0]}),
    }


def _pools() -> dict:
    return {DAYS[0]: [A, B], DAYS[1]: [A], DAYS[2]: [A, B]}


def check_aggregate(errs: list) -> None:
    """`aggregate_ohlcv`：价格取等权均值（nan 跳过）、成交量额求和、无成分日 = NaN。"""
    agg = aggregate_ohlcv(_pools(), DAYS, _panels())
    if list(agg.columns) != ["open", "high", "low", "close", "vol", "amount"]:
        errs.append(f"列顺序变了：{list(agg.columns)}")
        return
    got_close = agg["close"].tolist()
    want_close = [(10.5 + 20.5) / 2, 11.5, (12.5 + 22.5) / 2]
    if not np.allclose(got_close, want_close):
        errs.append(f"聚合 close 均值口径错：{got_close} != {want_close}")
    got_vol = agg["vol"].tolist()
    want_vol = [500.0, 200.0, 800.0]
    if not np.allclose(got_vol, want_vol):
        errs.append(f"vol 应求和（成分总成交量）：{got_vol} != {want_vol}")
    got_amt = agg["amount"].tolist()
    want_amt = [5000.0, 2000.0, 8000.0]
    if not np.allclose(got_amt, want_amt):
        errs.append(f"amount 应求和：{got_amt} != {want_amt}")
    # 当日无成分 → NaN（不是 0：0 会让 volume_ratio 变成 inf / 净值走平）
    agg_empty = aggregate_ohlcv({DAYS[0]: [], DAYS[1]: [A], DAYS[2]: []}, DAYS, _panels())
    if not (np.isnan(agg_empty["close"].iloc[0]) and np.isnan(agg_empty["vol"].iloc[2])):
        errs.append(f"无成分日应为 NaN：{agg_empty['close'].tolist()}")


def check_proxy(errs: list) -> None:
    """`proxy_ohlcv_frame`：close 逐位不变 / high≥close≥low / open 用前一日净值 / 量能透传。"""
    agg = aggregate_ohlcv(_pools(), DAYS, _panels())
    nav = pd.Series([1.0, 1.1, 1.2], index=pd.Index(DAYS), dtype="float64")
    fr = proxy_ohlcv_frame(pd.DataFrame({"close": nav}), agg)

    if list(fr.columns) != ["open", "high", "low", "close", "vol", "amount"]:
        errs.append(f"代理帧列不对：{list(fr.columns)}")
        return
    if not np.array_equal(fr["close"].to_numpy(), nav.to_numpy()):
        errs.append("close 被改动了（基准收益口径必须逐位不变）")
    if not bool((fr["high"] >= fr["close"]).all()):
        errs.append(f"high < close：{fr[['high', 'close']].to_dict()}")
    if not bool((fr["low"] <= fr["close"]).all()):
        errs.append(f"low > close：{fr[['low', 'close']].to_dict()}")
    # 形状：high/close = agg_high/agg_close
    ratio = (fr["high"] / fr["close"]).to_numpy()
    want = (agg["high"] / agg["close"]).to_numpy()
    if not np.allclose(ratio, want):
        errs.append(f"high 形状映射错：{ratio} != {want}")
    # open：第 t 日 = nav_{t-1} × agg_open_t / agg_close_{t-1}
    want_open = [nav.iloc[0] * agg["open"].iloc[0] / agg["close"].iloc[0],
                 nav.iloc[0] * agg["open"].iloc[1] / agg["close"].iloc[0],
                 nav.iloc[1] * agg["open"].iloc[2] / agg["close"].iloc[1]]
    if not np.allclose(fr["open"].to_numpy(), want_open):
        errs.append(f"open 隔夜口径错：{fr['open'].tolist()} != {want_open}")
    if not np.allclose(fr["vol"].to_numpy(), agg["vol"].to_numpy()):
        errs.append("vol 未透传")
    if not np.allclose(fr["amount"].to_numpy(), agg["amount"].to_numpy()):
        errs.append("amount 未透传")


def check_missing(errs: list) -> None:
    """聚合价缺数据 → high/low/open 为 NaN（走 default_pos 兜底），close 仍保留净值。"""
    agg = aggregate_ohlcv({DAYS[0]: [], DAYS[1]: [A], DAYS[2]: []}, DAYS, _panels())
    nav = pd.Series([1.0, 1.1, 1.2], index=pd.Index(DAYS), dtype="float64")
    fr = proxy_ohlcv_frame(pd.DataFrame({"close": nav}), agg)
    if not np.isnan(fr["high"].iloc[0]):
        errs.append("缺聚合价的日期 high 应为 NaN（不能伪造）")
    if float(fr["close"].iloc[0]) != 1.0:
        errs.append("close 不应因聚合缺数而丢失")
    if not np.isfinite(fr["high"].iloc[1]):
        errs.append("有成分的日期 high 应为有限值")


def main() -> int:
    errs: list = []
    check_aggregate(errs)
    check_proxy(errs)
    check_missing(errs)
    if errs:
        for e in errs:
            print(f"  ✗ {e}")
        print(f"[benchmark.proxy_ohlcv] ✗ {len(errs)} 项失败")
        return 1
    print("[benchmark.proxy_ohlcv] ✓ 3 项全部通过"
          "（聚合口径 / close 逐位不变 + 保序 / 缺数不伪造）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
