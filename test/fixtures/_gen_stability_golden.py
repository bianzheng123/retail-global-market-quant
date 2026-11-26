# -*- coding: utf-8 -*-
"""生成第 3 阶段第 2 步「稳定性」的**黄金基准**（`stability_golden.json`）。

为什么存在：`common.factor_operator.s3_single_filter.stability` 要做「拆三算子 + GPU 向量化」的重构，
验收要求「重构本身零漂移」。唯一可信的证据是：用**重构前**的实现跑一份确定性输入，
把结果冻结成 fixture；重构后用旧口径参数跑新实现，逐格比对。

输入构造是确定性的（固定 RNG seed + 固定日期网格 + 手写 regime 段），
所以任何时候重跑本脚本都得到同一份结果，diff 为空才说明基准没变。

运行（一次性；产物入库，脚本保留只为可复现）：

    PYTHONPATH=src python test/fixtures/_gen_stability_golden.py

覆盖的边界（都是重构最容易改坏的语义）：
  · 通过 / 反号年 hard / 不显著 soft / 滚动连续翻向 hard 四种结论；
  · 一半 NaN 的列、只有 40 个点的短列；
  · 期数不足被跳过的短 regime 段（落 skipped）；
  · 期数不足被跳过的短年份（重构后新增 year_skipped 审计）；
  · 段内 n 很小（2~6 期）时 NW-t 的病态行为（n=1 → NaN、n=2 → 负自相关使 |t| 极大）。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from common.factor_operator.s3_single_filter.stability import screen_stability

SEED = 20261107
N_DAYS = 1200
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stability_golden.json")

#: 手写 regime 段（含一个必然被跳过的短段，用于覆盖 skipped 分支）
REGIMES = [
    ("bull", "20100104", "20100630"),
    ("bear", "20100701", "20101231"),
    ("bull", "20110104", "20111230"),
    ("bear", "20120104", "20120629"),
    ("bull", "20120702", "20131231"),
    ("shock", "20140102", "20140110"),   # 仅 6 个交易日 → 日频段门槛 60 期，必然跳过
]

#: 旧口径（重构前 `train.yaml` 生效值）
CRITERIA = {
    "min_n": 30,
    "min_seg_days": 60,
    "min_seg_periods": 1,
    "stability_nw_t": 2.0,
    "roll_window": 244,
    "roll_min_periods": 150,
    "fail_streak": 3,
    "insig_tol_ratio": 0.25,
    "predict_days": 1,
}


def _build_ic() -> pd.DataFrame:
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2010-01-04", periods=N_DAYS)]
    rng = np.random.default_rng(SEED)
    cols = {}

    # ① 稳定有效：全样本 IC 均值显著为正 → 应通过
    cols["steady_ok"] = rng.normal(0.03, 0.08, N_DAYS)

    # ② 某一年整体反向 → hard（反号年）
    x = rng.normal(0.03, 0.08, N_DAYS)
    y2012 = np.array([d.startswith("2012") for d in days])
    x[y2012] = rng.normal(-0.05, 0.08, int(y2012.sum()))
    cols["rev_year_2012"] = x

    # ③ 极弱均值：方向同向但大面积不显著 → soft
    cols["weak_insig"] = rng.normal(0.002, 0.10, N_DAYS)

    # ③b 每段均值恰好固定为 +0.004、段内波动 0.10：
    #    → 所有段方向同向（不触发 hard），但每段 |NW-t| 都远小于 2（纯 soft）。
    #    这是「方向对但强度到处不够」的构造性案例，专门覆盖 soft 的段维度路径。
    x = rng.normal(0.0, 0.10, N_DAYS)
    for _lab, _st, _ed in REGIMES:
        m = np.array([_st <= d <= _ed for d in days])
        if m.sum() == 0:
            continue
        seg = x[m]
        x[m] = (seg - seg.mean()) + 0.004
    cols["weak_all_soft"] = x

    # ③c 纯 soft（段 + 年，不含滚动）：只保留前 300 个观测
    #    → 300 < roll_window+roll_min_periods = 394，滚动均值不产出（n_windows=0），
    #      于是这条因子只剩「段/年方向 + 显著性」两关；
    #      段内均值固定 +0.004（方向全同向，不触发 hard）、段内波动 0.10（|NW-t| 远小于 2）
    #    → 必然走 soft 分支。这是 A 段验收里唯一覆盖「段不显著占比」的案例。
    x_short = x.copy()
    x_short[140:] = np.nan
    cols["weak_soft_short"] = x_short

    # ④ 尾段持续反向 → 滚动窗连续翻向 hard
    x = rng.normal(0.03, 0.08, N_DAYS)
    x[-320:] = rng.normal(-0.07, 0.08, 320)
    cols["flip_tail"] = x

    # ⑤ 一半为 NaN（覆盖率不足但不应崩）
    x = rng.normal(0.03, 0.08, N_DAYS)
    x[: N_DAYS // 2] = np.nan
    cols["half_nan"] = x

    # ⑥ 只有 40 个点（短面板）
    x = np.full(N_DAYS, np.nan)
    x[:40] = rng.normal(0.03, 0.08, 40)
    cols["short_40"] = x

    df = pd.DataFrame(cols, index=days)
    return df.astype("float32")


def main() -> None:
    ic = _build_ic()
    out_rows, regime_rows, year_rows, roll_rows, skip_rows = screen_stability(
        ic, list(ic.columns), list(ic.index), REGIMES,
        sorted({d[:4] for d in ic.index}), CRITERIA)
    payload = {
        "meta": {
            "note": "旧实现 screen_stability 的冻结结果，供重构后逐值等价验收；勿手改",
            "seed": SEED,
            "n_days": N_DAYS,
            "factors": list(ic.columns),
            "regimes": [list(r) for r in REGIMES],
            "years": sorted({d[:4] for d in ic.index}),
            "criteria": CRITERIA,
        },
        "out": out_rows,
        "regime": regime_rows,
        "year": year_rows,
        "rolling": roll_rows,
        "skipped": skip_rows,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
    print(f"wrote {OUT}")
    print("out:", [(r["factor_id"], r["pass"]) for r in out_rows])
    print("skipped 段:", len(skip_rows), "| regime 行:", len(regime_rows),
          "| year 行:", len(year_rows), "| rolling 行:", len(roll_rows))


if __name__ == "__main__":
    main()
