# -*- coding: utf-8 -*-
"""common.factor_operator.s2_preprocess.normalize：**第 2 步 · 归一化 / 去极值 / 中性化**（中立层）。

两条策略线的 s2 做的是同一件事的两种维度形态，这里统一入口、按维度分派，**实现不共享公式**：

| 形态 | 选股（截面） | 择时（时序） |
|---|---|---|
| 用途 | 同一日**跨资产**可比 | 同一序列**跨期**可比 |
| 标准化 | `normalize(axis="xsec", method="zscore")` → `(x−行均值)/行标准差` | `normalize(axis="ts", method="rank_pct")` → `rolling(w).rank(pct=True)` |
| 去极值 | `winsorize_rows`（逐日截面 `median ± k·1.4826·MAD`） | 无（滚动分位天然压尾） |
| 中性化 | `size_neutral_rows`（逐日截面对 `lnmv` 回归取残差）/ `industry_neutral_rows`（逐日截面按行业组内去均值取残差） | 无（单资产无横截面暴露） |

## 为什么 axis="xsec" 下还分 Series / DataFrame

选股的截面标准化有两个调用形态，语义相同、轴不同：

* **Series**（一条截面，如线上单日打分）→ `(x−mean)/std`，标量均值方差；
* **DataFrame**（`index=交易日, columns=资产`，如训练面板）→ **逐行** 去行均值、除行标准差。

两者都是「同一截面内可比」，所以同属 `axis="xsec"`；但一个是一维、一个是二维，
不强行套同一个 numpy 表达式（`zscore_rows` 的 `ddof`/`fill_zero` 语义也不同）。

## 阈值不进本层

`axis="ts"` 的 `window` / `min_periods` **必须由调用方显式传入**：择时的 `min_periods`
读 `config/timings/gates.yaml`（`timings.config.params.min_periods_of`），选股的去极值 `k`
读 `train.yaml`。本层只吃数字，不读任何 config——这是 `common` 层的硬边界。

## 性能约束（不许改）

`winsorize_rows` / `size_neutral_rows` 是选股面板热路径（5036 列 × 3000 行，单因子约 1.2~2.2s）：
* 面板本就是 float32，**直算 float32**、不转 float64（转一次多 2 倍内存）；
* `np.clip` 的上下界也保持 float32，否则 `-inf` 会把结果提升成 float64；
* `nanmedian(..., overwrite_input=True)` 允许原地排序省一份临时量。
搬移时逐字保留这些写法，别为「可读性」引入 `astype("float64")`。

自检：`python test/common/factor_operator/test_normalize_axis.py`
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd

#: 归一化形态（`xsec` = 同一截面内；`ts` = 同一序列跨期）
NORMALIZE_AXES = ("xsec", "ts")

#: 归一化方法（`zscore` 只配 `xsec`；`rank_pct` 只配 `ts`）
NORMALIZE_METHODS = ("zscore", "rank_pct")

#: 形态 → 唯一允许的方法（混用会静默改口径）
_AXIS_METHODS = {"xsec": ("zscore",), "ts": ("rank_pct",)}

# MAD -> 标准差的稳健换算系数（正太白噪声下 1.4826·MAD ≈ σ）
MAD_TO_SIGMA = 1.4826
# 市值回归的方差下限（低于视为截面无量纲差异：停牌/单一市值）
_VAR_EPS = 1e-12


# --------------------------------------------------------------------------- #
# 一、统一入口（按维度分派）
# --------------------------------------------------------------------------- #
def normalize(values: Any, *, axis: str,
              method: Optional[str] = None,
              window: Optional[int] = None, min_periods: Optional[int] = None,
              dropna: bool = False, std_zero: str = "zero", ddof: int = 1,
              fill_zero: bool = True) -> Any:
    """归一化唯一入口：`axis` 选维度、`method` 选公式，两个分支各自独立实现。

    `axis="xsec"`（选股，同一截面内可比）
        · `Series` → 单截面 z-score（`dropna` / `std_zero` / `ddof` 语义见 `cross_zscore`）
        · `DataFrame` → **逐行** z-score（`fill_zero` / `ddof`）
    `axis="ts"`（择时，同一序列跨期可比）
        · 滚动分位 `rolling(window).rank(pct=True)`；`window` / `min_periods` 必填
          （阈值来自各域 config，本层不读配置）

    返回类型跟随输入（Series → Series、DataFrame → DataFrame）。
    """
    if axis not in NORMALIZE_AXES:
        raise ValueError(f"[normalize] axis 只支持 {NORMALIZE_AXES}，收到 {axis!r}")
    method_name = _AXIS_METHODS[axis][0] if method is None else str(method)
    if method_name not in _AXIS_METHODS[axis]:
        raise ValueError(
            f"[normalize] axis={axis!r} 只支持 method={_AXIS_METHODS[axis]}，收到 {method_name!r}"
            "（截面标准化与时序分位是两个物理量，不能互换）")
    if axis == "ts":
        if window is None or int(window) < 1:
            raise ValueError("[normalize] axis='ts' 必须显式给 window（本层不读 config）")
        if min_periods is None:
            raise ValueError("[normalize] axis='ts' 必须显式给 min_periods（阈值归各域 config）")
        return _rolling_rank_pct(values, int(window), int(min_periods))
    if isinstance(values, pd.DataFrame):
        return zscore_rows(values, fill_zero=fill_zero, ddof=ddof)
    return cross_zscore(values, dropna=dropna, std_zero=std_zero, ddof=ddof)


# --------------------------------------------------------------------------- #
# 二、截面 z-score（选股）
# --------------------------------------------------------------------------- #
def cross_zscore(series_value: Any, dropna: bool = False,
                 std_zero: str = "zero", ddof: int = 1) -> Any:
    """单截面 z-score：z=(x-mean)/std（skipna、ddof=1）。

    dropna   True=只在有效值上算并返回有效值 index；False=保留原 index（NaN 原样保留）
    std_zero "zero"=std 为 0/NaN 时整条置 0；"nan"=置 NaN（由调用方决定填充）
    """
    if std_zero not in ("zero", "nan"):
        raise ValueError(f"[normalize] std_zero 非法: {std_zero!r}（应为 zero / nan）")
    series_value = series_value.astype(float)
    work = series_value.dropna() if dropna else series_value
    std = work.std(ddof=ddof)
    if std_zero == "zero":
        if pd.isna(std) or std == 0:
            return pd.Series(0.0, index=work.index)
        return (work - work.mean()) / std
    z = work.sub(work.mean()).div(std if (not pd.isna(std) and std != 0) else np.nan)
    return z.replace([np.inf, -np.inf], np.nan)


def zscore_rows(frame: Any, fill_zero: bool = True,
                ddof: int = 1) -> Any:
    """逐行（每个周期）截面 z-score：z=(x - 行均值)/行标准差（skipna、ddof=1）。

    fill_zero True=NaN/inf 一律填 0（避免合成累加被 NaN 污染）；False=保留 NaN。
    """
    mu = frame.mean(axis=1)
    sd = frame.std(axis=1, ddof=ddof).replace(0, np.nan)
    z = frame.sub(mu, axis=0).div(sd, axis=0)
    z = z.replace([np.inf, -np.inf], np.nan)
    return z.fillna(0.0) if fill_zero else z


# --------------------------------------------------------------------------- #
# 三、滚动分位（择时）
# --------------------------------------------------------------------------- #
def _rolling_rank_pct(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """滚动分位（0~1，越大越靠窗口高位）：`rolling(window).rank(pct=True)`。

    **右端含当日**（`t` 日收盘后可得），不做任何位移；位移的唯一位置在
    `timings.s5_composite.signals` 末尾的 `shift(1)`。这里再 shift 会变成双重延迟。
    窗口内有效样本 < `min_periods` → NaN（**不是 0.5**：凭空给「中性」会让预热期意外满仓）。
    窗口内全为同一数值时 pandas 返回 1.0（rank ties 取最大名次）——语义是
    「当前值不低于窗口内任何值」，边界写进文档，不在这里改写。
    """
    series_value = pd.Series(series, dtype="float64").sort_index()
    return series_value.rolling(int(window), min_periods=int(min_periods)).rank(pct=True)


# --------------------------------------------------------------------------- #
# 四、去极值 / 市值中性（选股面板专用，无时序对应物）
# --------------------------------------------------------------------------- #
def winsorize_rows(frame: pd.DataFrame, k: float = 3.0) -> pd.DataFrame:
    """逐日截面 MAD 去极值：`clip(x, median ± k·1.4826·MAD)`。

    · `k <= 0` 原样返回；MAD 为 0 / 全空 / 非有限的行原样返回（不做「压成常数」这种伤害）；
    · NaN 原样保留（本层不填充缺失，填充口径由打分层决定）。
    """
    if frame is None or frame.empty or float(k) <= 0:
        return frame
    # float32 直算：面板本就是 float32，转 float64 会多一份 2 倍内存的拷贝（5036 列 × 3000 行
    # 实测 2.2s → 1.2s/因子），而 MAD 倍数对毫厘级精度不敏感（clip 边界差异在 1e-7 量级）。
    array_data = frame.to_numpy(dtype="float32", na_value=np.nan)
    with warnings.catch_warnings():
        # 全空行会让 nanmedian 抛 "All-NaN slice encountered"，属预期情况
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(array_data, axis=1)
        # overwrite_input：偏差数组是临时变量，允许原地排序，省一份内存
        mad = np.nanmedian(np.abs(array_data - med[:, None]), axis=1, overwrite_input=True)
    scale = MAD_TO_SIGMA * mad
    ok = np.isfinite(med) & np.isfinite(scale) & (scale > 0)
    if not ok.any():
        return frame
    # 上下界也保持 float32：否则 `np.where` 会因 -inf 提升成 float64，clip 结果翻倍再转回 float32
    lo = np.where(ok, med - np.float32(k) * scale, np.float32(-np.inf)).astype("float32")
    hi = np.where(ok, med + np.float32(k) * scale, np.float32(np.inf)).astype("float32")
    out = np.clip(array_data, lo[:, None], hi[:, None])     # np.clip 对 NaN 仍返回 NaN
    return pd.DataFrame(out, index=frame.index, columns=frame.columns, dtype="float32")


def size_neutral_rows(frame: pd.DataFrame, lnmv: pd.DataFrame, min_n: int = 20,
                      stats: Optional[Dict] = None, who: str = "") -> pd.DataFrame:
    """逐日截面对 `lnmv` 做含截距一元回归，返回残差（市值中性）。全向量化，无逐行循环。

    lnmv : `index=交易日 / columns=代码` 的对数市值面板（会被 reindex 到 `df` 的形状）
    当日有效样本 < `min_n` 或市值截面方差≈0 → 当日整行原样返回（计入 skipped 计数）
    """
    if frame is None or frame.empty or lnmv is None:
        return frame
    x_df = lnmv
    if isinstance(x_df, pd.Series):
        x_df = x_df.to_frame().T
    if not isinstance(x_df, pd.DataFrame):
        raise SystemExit(f"[normalize] lnmv 必须是 DataFrame，得到 {type(x_df).__name__}（{who}）")
    x_df = x_df.reindex(index=frame.index, columns=frame.columns)
    Y = frame.to_numpy(dtype=np.float64)
    X = x_df.to_numpy(dtype=np.float64)
    ok = np.isfinite(Y) & np.isfinite(X)
    n = ok.sum(axis=1).astype(np.float64)
    Yz = np.where(ok, Y, 0.0)
    Xz = np.where(ok, X, 0.0)
    safe_n = np.maximum(n, 1.0)
    mx = Xz.sum(axis=1) / safe_n
    my = Yz.sum(axis=1) / safe_n
    dx = (Xz - mx[:, None]) * ok
    dy = (Yz - my[:, None]) * ok
    vx = (dx * dx).sum(axis=1) / safe_n
    cov = (dx * dy).sum(axis=1) / safe_n
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(vx > _VAR_EPS, cov / np.where(vx > _VAR_EPS, vx, 1.0), 0.0)
    alpha = my - beta * mx
    resid = Y - (alpha[:, None] + beta[:, None] * X)
    usable = (n >= float(min_n)) & (vx > _VAR_EPS) & np.isfinite(beta)
    out = np.where(ok & usable[:, None], resid, Y)
    skipped = int((~usable).sum())
    if stats is not None and skipped:
        stats["size_skipped_days"] = int(stats.get("size_skipped_days", 0)) + skipped
    return pd.DataFrame(out, index=frame.index, columns=frame.columns, dtype="float32")


def industry_neutral_rows(frame: pd.DataFrame, ind: pd.DataFrame, min_group: int = 5,
                          stats: Optional[Dict] = None, who: str = "") -> pd.DataFrame:
    """逐日截面按**行业组内去均值**取残差（等价「行业哑变量 + 截距」OLS）。

    为什么用去均值而不是逐组 `lstsq`：对「整组哑变量 + 截距」做 OLS，残差在每组的均值恒为 0，
    与「组内减去组均值」逐元素等价；但后者不需要构造 31 列哑变量矩阵、也不需要每行解一次最小二乘，
    实测在 5036 列 × 3000 行面板上只比 `size_neutral_rows` 多约 0.3s/因子。

    ind : `index=交易日 / columns=代码` 的**行业码面板**（会被 reindex 到 `df` 的形状）；
          NaN = 当日无行业归属（该格保持原值并计入 `industry_missing` 计数）
    min_group : 组内**有效样本**下限（`< 2` 无意义：单成员组去均值会把值抹成 0）
    当日某组有效样本 < `min_group` → 该组当日保持原值（计入 `industry_skipped`，不静默糊掉）

    NaN 语义：`df` 的 NaN 原样保留（本层不填充，填充由打分层决定）。
    返回 float32（面板热路径，与 `winsorize_rows` / `size_neutral_rows` 一致）。
    """
    if frame is None or frame.empty or ind is None:
        return frame
    k_min = int(min_group)
    if k_min < 2:
        raise SystemExit(
            f"[normalize] min_group={min_group} 非法：单成员组去均值会把该股票抹成 0"
            f"（本层不做「抹平」这种伤害；{who}）")

    code_df = ind
    if isinstance(code_df, pd.Series):
        code_df = code_df.to_frame().T
    if not isinstance(code_df, pd.DataFrame):
        raise SystemExit(
            f"[normalize] 行业码面板必须是 DataFrame，得到 {type(code_df).__name__}（{who}）")
    code_df = code_df.reindex(index=frame.index, columns=frame.columns)

    Y = frame.to_numpy(dtype="float32", na_value=np.nan)
    C = code_df.to_numpy(dtype="float32", na_value=np.nan)
    has_ind = np.isfinite(C)
    usable = has_ind & np.isfinite(Y)
    if not usable.any():
        return frame

    # 行业码 → 稠密下标（组数很少：申万一级 31 类，因此用 (行 × 组) 的累加矩阵即可，无需 groupby）
    uniq = np.unique(C[has_ind])
    n_group = int(uniq.size)
    n_row = int(Y.shape[0])
    slot = np.zeros(C.shape, dtype=np.int64)
    slot[has_ind] = np.searchsorted(uniq, C[has_ind])

    row_of = np.broadcast_to(np.arange(n_row, dtype=np.int64)[:, None], C.shape)[usable]
    flat = row_of * n_group + slot[usable]
    size = n_row * n_group
    sums = np.bincount(flat, weights=Y[usable].astype(np.float64), minlength=size)
    counts = np.bincount(flat, minlength=size).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.divide(sums, counts, out=np.zeros(size, dtype=np.float64), where=counts > 0)
    means = means.reshape(n_row, n_group)
    group_ok = counts.reshape(n_row, n_group) >= float(k_min)

    row_idx = np.arange(n_row, dtype=np.int64)[:, None]
    hit = usable & group_ok[row_idx, slot]
    resid = Y - means[row_idx, slot].astype("float32")
    out = np.where(hit, resid, Y).astype("float32")

    if stats is not None:
        stats["industry_participated"] = int(stats.get("industry_participated", 0)) + int(hit.sum())
        stats["industry_skipped"] = int(stats.get("industry_skipped", 0)) + int((usable & ~hit).sum())
        stats["industry_missing"] = int(stats.get("industry_missing", 0)) + int(
            (np.isfinite(Y) & ~has_ind).sum())
    return pd.DataFrame(out, index=frame.index, columns=frame.columns, dtype="float32")


__all__ = [
    "NORMALIZE_AXES", "NORMALIZE_METHODS", "MAD_TO_SIGMA",
    "normalize", "cross_zscore", "zscore_rows",
    "winsorize_rows", "size_neutral_rows", "industry_neutral_rows",
]
