# -*- coding: utf-8 -*-
"""common.factor_operator.s4_group_filter.collinearity：**相关去重 + VIF**（多因子取舍）——中立层。

2026-11-04 由 `equity_selection.multifactor.s4_group_filter.collinearity` 上提（用户决议：
选股截面与择时实例间相关共用同一份判定）。选股侧原模块保留薄转发，唯一实现是这里。

**多因子取舍**，两个算子（2026-11-07 合并相关判定；2026-11-20 起贪心被两处调用）：
  `factor_corr_filter`：**统一贪心去冗余**——基底（可空、永不淘汰）作为保留集首成员，
  候选按 |ICIR| 降序逐个与保留集全体比 |ρ|；无基底时退化为纯贪心。选股侧两处调用它：
  第 1 步「因子值相关」（同日截面因子值相关阵）与第 2 步「因子 IC 相关」（IC 序列相关阵），
  靠 `staged_drop_tag` 区分淘汰标签；择时侧把因子实例当股票、传分位序列相关阵，同一实现。
  合并前它是「基底相关」+「候选间贪心」两个函数（2026-11-03 拆分），数学上等价；
  `apply_vif`：成组共线（VIF）+ 条件数诊断（在相关去冗余后的保留集上重算）。
判据是「需要多个因子一起看」，所以归 `s4_group_filter/`，不进 `s3_single_filter/`。

GPU 相关算子（`_triu_pairs` / `_pair_corr_day` / `xsec_corr_mean_rows` / `xsec_vif_rows`）
在本文件；rank 张量层从 `common.factor_operator.ic_engine` 复用（`_rank_axis1_t` / `_nansum0`，
只有一份），设备层在 `src/common/util/gpu.py`。
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import os

import numpy as np
import pandas as pd

from common.factor_operator.ic_engine import _nansum0, _rank_axis1_t
from common.util import gpu

#: 逐对相关时一次算多少对（控制 `(P, S)` 临时张量，防显存分配器碎片化）
PAIR_CHUNK = 1200

#: VIF 上限（奇异日 / 完全共线时把不可信的逆矩阵对角压到这个值）
VIF_PERFECT = 1e6

# --------------------------------------------------------------------------- #
# 第 4 阶段 · 相关性算子（截面 Spearman 期均值 / 逐日 VIF / 条件数）
# --------------------------------------------------------------------------- #
def recent_dates(trade_days: Sequence[str], n: int) -> List[str]:
    """取**训练段最后 n 个交易日**作为相关 / VIF 的取样窗口（末尾窗口，保持升序）。

    为什么是末尾而不是等距抽样（2026-11-07 改，原 `sample_dates` 用 `np.linspace` 等距抽）：
    因子间的截面相关性是**时变**的（风格切换、拥挤度变化、政策环境变化），把训练段全期
    等距摊平会把早期结构平均进来，得到的 ρ 不代表「当前这批因子有多像」。业界做法是
    **固定有限窗口且取离当前最近的一段**：
      · Avellaneda & Lee《Statistical Arbitrage in the U.S. Equities Market》的 PCA 相关矩阵
        用固定 **252 交易日（1 年）** 滚动窗口，并明确反对长窗口（"M≫N 会把经济上无关的
        远期过去算进来"；见 Hudson & Thames ArbitrageLab 复现文档）；
      · Barra 类因子协方差矩阵用半年~一年窗口 + 半衰指数加权（中泰金工 CNE6 下篇）。
    具体取值见 `config/equity_selection/multifactor/train.yaml` 的 `s4_group_filter.common.window_days`
    与 `research/keep/其他/参数依据档案.md`。

    参数
      trade_days : 升序交易日序列（训练段）。不复制内部元素，只切片。
      n          : 窗口长度（交易日）。`<= 0` 直接 `SystemExit`——空窗口会让相关矩阵全为
                   NaN，在 `factor_corr_filter` 里等于「不判定 = 不淘汰」，静默失效比报错更危险。
    返回：末尾 `n` 个交易日（升序）；训练段不足 `n` 天时返回全部（调用方打印实际天数）。
    """
    n = int(n)
    if n <= 0:
        raise SystemExit(
            f"[collinearity] 取样窗口非法（window_days={n}）：必须是正整数交易日数；"
            "空窗口会让相关/VIF 全为 NaN 并静默退化成「不淘汰」")
    days = list(trade_days)
    return days[-n:] if len(days) > n else days


# --------------------------------------------------------------------------- #
# 四·一、逐日截面 Spearman 的 GPU 张量层
# --------------------------------------------------------------------------- #
def _triu_pairs(n_cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """上三角成对下标 `(P,)`（i<j，按行优先字典序，与 pandas 的列序一致）。"""
    i, j = np.triu_indices(n_cols, k=1)
    return i, j


def _pair_corr_day(sub: np.ndarray, pi: np.ndarray, pj: np.ndarray,
                   min_overlap_stocks: int) -> float:
    """单日 (S, K) → 上三角 `(P,)` 相关值（NaN = 样本不足 / 零方差）。

    逐对在**自己的完整样本**上重排再 Pearson —— 这正是 pandas 3.x
    `corr(method="spearman", min_periods=…)` 的实际语义（不是「整表 rank 一次」，
    缺失样本下两者差可达 1e-3）。
    """
    torch_mod = gpu.torch()
    Ai = sub[:, pi].T                                        # (P, S)
    Aj = sub[:, pj].T
    # pandas `DataFrame.corr` 会把 `±inf` 当缺失丢掉（实测 pair 相关与「删掉 inf 行」一致），
    # 所以这里用 isfinite；注意与 `stratify_factor`（`.notna()`，inf 有效）**口径不同**。
    ok = torch_mod.isfinite(Ai) & torch_mod.isfinite(Aj)
    n = ok.sum(dim=1)
    rf = _rank_axis1_t(Ai, ok).to(torch_mod.float64)
    rr = _rank_axis1_t(Aj, ok).to(torch_mod.float64)
    cn = n.clamp(min=1).to(torch_mod.float64)
    nan = torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=Ai.device)
    zero = torch_mod.zeros((), dtype=torch_mod.float64, device=Ai.device)
    meanF = _nansum0(rf, cn)
    meanR = _nansum0(rr, cn)
    Ac = torch_mod.where(ok, rf - meanF[:, None], zero)
    Bc = torch_mod.where(ok, rr - meanR[:, None], zero)
    dot_product = torch_mod.einsum("ij,ij->i", Ac, Bc)
    denA = torch_mod.sqrt(torch_mod.einsum("ij,ij->i", Ac, Ac))
    denB = torch_mod.sqrt(torch_mod.einsum("ij,ij->i", Bc, Bc))
    den = denA * denB
    corr = torch_mod.where(den > 0, dot_product / den, nan)
    return torch_mod.where(n >= int(min_overlap_stocks), corr, nan)


def xsec_corr_mean_rows(vals: np.ndarray, groups: Sequence[Any],
                        min_overlap_stocks: int = 30) -> pd.DataFrame:
    """堆叠长表 → 逐日截面 Spearman 期均值矩阵 `(K, K)`（替代 pandas 逐日 `corr`）。

    `vals`   : `(R, K)` float32，行 = (日期, 代码)，缺失写 NaN
    `groups` : 每日的行下标数组列表（`long.groupby(level=0).indices` 的顺序）

    返回 `(mean_corr, n_dates)`：逐日算完整矩阵 → 只累加有限值 → 除有效日数 → 对角置 1。
    """
    with gpu.dev_ctx():
        V = gpu.to_dev(np.asarray(vals, dtype="float32"))
        K = V.shape[1]
        pi_np, pj_np = _triu_pairs(K)
        pi = gpu.to_dev(pi_np.astype("int64"))
        pj = gpu.to_dev(pj_np.astype("int64"))
        total = np.zeros((K, K), dtype="float64")
        pair_count = np.zeros((K, K), dtype="float64")
        n_dates = 0
        P = int(pi_np.size)
        for day_pos, day_indexes in enumerate(groups):
            idx_np = np.asarray(day_indexes, dtype="int64")
            if idx_np.size < 2:
                continue
            sub = V[gpu.to_dev(idx_np)]
            # 成对计算按块切：单块 `(PAIR_CHUNK, S)` 的 int64 order 只有几十 MB，
            # 避免「每天一个不同形状」把 PyTorch 缓存分配器顶到 20GB+（实测会顶满 24GB 卡）。
            corr_values = np.empty(P, dtype="float64")
            for a in range(0, P, PAIR_CHUNK):
                sl = slice(a, min(a + PAIR_CHUNK, P))
                corr_values[sl] = gpu.to_host(_pair_corr_day(sub, pi[sl], pj[sl], int(min_overlap_stocks)))
            if day_pos % 16 == 15:
                gpu.clear()
            cc = np.full((K, K), np.nan, dtype="float64")
            cc[pi_np, pj_np] = corr_values
            cc = np.where(np.isfinite(cc), cc, np.where(np.isfinite(cc.T), cc.T, np.nan))
            okmask = np.isfinite(cc)
            if not okmask.any():
                continue
            total[okmask] += cc[okmask]
            pair_count[okmask] += 1.0
            n_dates += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(pair_count > 0, total / np.maximum(pair_count, 1.0), np.nan)
        np.fill_diagonal(mean, 1.0)
        return mean, int(n_dates)


def xsec_corr_mean(long: pd.DataFrame, min_overlap_stocks: int = 30,
                   workers: int = 1) -> pd.DataFrame:
    """逐日截面 Spearman 相关 → 对期取均值（第 1/2 步共用的判定口径，**GPU 实现**）。

    为什么不用「全样本堆叠成一个长表算一次相关」：池每天有成分变动、因子截面均值随时间
    漂移，堆叠样本会把「时序漂移」混进相关性，得到一个既不是截面、也不是时序的伪相关。
    文献与实务一致做法是**每期截面算一次、再对期取平均**，这样得到的 ρ 才对应
    「同一天里两个因子给同一批股票排名的相似度」。

    **口径 = pandas 3.x 的逐对重排**：每对因子只在**自己的成对完整样本**上 rank 再 Pearson，
    不是「整表 rank 一次再 Pearson」（缺失样本下两者差可达 1e-3）。GPU 版把这个过程
    矩阵化：一天的上三角 `P=K(K-1)/2` 对一次排完（`(P, S)` 一次 sort），
    累加与对角/死列处理与旧实现逐句对应。

    参数
      long       : index=MultiIndex(日期, 代码)、columns=因子 id 的面板（已预处理）
      min_overlap_stocks : 单日一对因子共同有效的**股票只数**下限。低于则该日该对记 NaN
                   并跳过（NaN 在 `factor_corr_filter` 里等于「无法判定 = 不淘汰」，
                   不是「不通过」；全部抽样日都不足时该对全程放行）
      workers    : **GPU 路径下忽略**（保留形参只为兼容既有调用；批处理已在卡上并行）

    返回 (mean_corr: DataFrame, n_dates: int)。对角线强制 1.0，无有效日的对记 NaN。
    """
    cols = list(long.columns)
    n_cols = len(cols)
    if n_cols == 0 or long.empty:
        return pd.DataFrame(), 0
    groups = [np.asarray(pos) for pos in long.groupby(level=0, sort=False).indices.values()]
    mean, n_dates = xsec_corr_mean_rows(
        long.to_numpy(dtype="float32"), groups, int(min_overlap_stocks))
    out = pd.DataFrame(mean, index=cols, columns=cols).astype("float32")
    # 整列无有效值（因子全 NaN）时对角线也不该留 1.0 假象
    dead = [col_name for col_name in cols if not np.isfinite(long[col_name].to_numpy(dtype="float64")).any()]
    if dead:
        out.loc[dead, :] = np.nan
        out.loc[:, dead] = np.nan
    return out, int(n_dates)


def xsec_vif_rows(vals: np.ndarray, groups: Sequence[Any],
                  min_overlap_stocks: int = 30, min_n: int = 30,
                  cap: float = 1e6
                  ) -> Tuple[pd.DataFrame, int, int]:
    """逐日 `dropna(any)` → rank → 相关阵 → `pinv` 对角 → 跨日中位数（VIF）。

    返回 `(vif (K,), n_dates, n_perfect)`；单日矩阵必然半正定，故逐日求逆再取中位数
    （跨日均值矩阵不保证 PSD，会出负 VIF）。
    """
    torch_mod = gpu.torch()
    with gpu.dev_ctx():
        V = gpu.to_dev(np.asarray(vals, dtype="float32"))
        K = V.shape[1]
        # 全 NaN 列先摘出去：`dropna(how="any")` 是逐行求交，一列全空会把每天的所有行都清掉，
        # 结果整张 VIF 表变 NaN（真实场景里偶发缺数的因子不该毁掉其余因子的体检）。
        live = gpu.to_host(torch_mod.isfinite(V).any(dim=0))
        live_idx = np.flatnonzero(live)
        out = np.full(K, np.nan)
        if live_idx.size < 2:
            out[live_idx] = 1.0
            return out, 0, 0
        V = V[:, gpu.to_dev(live_idx.astype("int64"))]
        K = int(live_idx.size)
        need = max(int(min_n), int(min_overlap_stocks))
        vals_out = [[] for _ in range(K)]
        n_dates = 0
        n_perfect = 0
        for day_indexes in groups:
            idx_np = np.asarray(day_indexes, dtype="int64")
            if idx_np.size < need:
                continue
            sub = V[gpu.to_dev(idx_np)]
            ok = ~torch_mod.isnan(sub).any(dim=1)                   # dropna(how="any") = 全部非空
            if int(ok.sum()) < need:
                continue
            g = sub[ok]
            # 列方向 rank：`_rank_axis1_t` 是按 dim=1（行内）排的，所以先转置
            ranked = _rank_axis1_t(g.T, torch_mod.ones_like(g.T, dtype=torch_mod.bool),
                                   nan_only=True).T.to(torch_mod.float64)
            if not bool(torch_mod.isfinite(ranked).all()):
                continue
            sd = ranked.std(dim=0, unbiased=True)
            if not bool((sd > 0).all()):
                continue
            R = torch_mod.corrcoef(ranked.T)
            if not bool(torch_mod.isfinite(R).all()):
                continue
            eig = torch_mod.linalg.eigvalsh(R)
            perfect = bool(float(eig[0]) <= 1e-10)
            vif = torch_mod.diagonal(torch_mod.linalg.pinv(R, hermitian=True)).to(torch_mod.float64)
            big = torch_mod.tensor(float(cap), dtype=torch_mod.float64, device=vif.device)
            vif = torch_mod.where(torch_mod.isfinite(vif) & (vif > 0), vif, big)
            if perfect:
                n_perfect += 1
                # 奇异日（存在完全共线对）整矩阵求逆不可信 → 按原口径把所有 VIF 抬到上限
                vif = torch_mod.maximum(vif, big)
            vif_value = gpu.to_host(torch_mod.minimum(vif, big))
            for j in range(K):
                vals_out[j].append(float(vif_value[j]))
            n_dates += 1
        med = np.array([float(np.median(vif_value)) if vif_value else float("nan") for vif_value in vals_out])
        out[live_idx] = med
        return out, int(n_dates), int(n_perfect)


def xsec_vif(long: pd.DataFrame, min_overlap_stocks: int = 30,
             min_n: int = 30) -> Tuple[pd.DataFrame, int, int]:
    """逐日截面 VIF → 跨日取中位数（第 2 步成组共线层，**GPU 实现**）。

    调用方必须传「第 1 步存活者 + 基底」的列子集：VIF 是**相对当组其余因子**的回归 R²，
    在含完全共线对的全候选集上算会让整矩阵奇异、所有 VIF 被抬到 `VIF_PERFECT`，失去区分度。

    VIF_j = 1/(1−R²_j)，R²_j 是「因子 j 对其余因子回归」的决定系数；直接等价于
    「相关矩阵求逆取对角」：`VIF_j = [R⁻¹]_jj`。这里逐日算，因为：
      · 单日截面相关阵必然半正定（成对 NaN 会破坏 PSD，故先 dropna(how="any")）；
      · 对期取均值后的矩阵不保证 PSD，直接求逆可能出负 VIF（无意义）。
    因子值先做 rank 变换再求相关阵，与 Spearman 自洽（口径与 `xsec_corr_mean` 一致）。

    `min_overlap_stocks` 与 `min_n` 在这里**取大**（`need = max(min_n, min_overlap_stocks)`）：
    VIF 要在「所有因子当天都非缺失」的整行样本上算相关阵，所以两者都是「这一天够不够格」的
    门槛，取更严的那个。不达标 → 该日整天跳过（不跨日中位数）；窗口内全跳 → VIF 全 NaN
    → `apply_vif` 不剔任何因子（门槛空转，报告里读到的是「算不出来」而非「没有共线」）。

    返回 (vif_df: DataFrame(factor_id, vif), n_dates, n_perfect)。
    单日矩阵奇异（存在完全共线对）计入 `n_perfect`，该日 VIF 抬到 `VIF_PERFECT` 上限。
    """
    cols = list(long.columns)
    if not cols or long.empty:
        return pd.DataFrame({"factor_id": [], "vif": []}), 0, 0
    groups = [np.asarray(pos) for pos in long.groupby(level=0, sort=False).indices.values()]
    vif, n_dates, n_perfect = xsec_vif_rows(
        long.to_numpy(dtype="float32"), groups, int(min_overlap_stocks), int(min_n),
        cap=float(VIF_PERFECT))
    return (pd.DataFrame({"factor_id": cols, "vif": [float(vif_value) for vif_value in vif]}),
            int(n_dates), int(n_perfect))


def eigen_cond(corr: Any) -> Dict[str, Optional[float]]:
    """相关矩阵 → 特征值与条件数（`cond = sqrt(λmax/λmin)`，对应对称标准化矩阵口径）。

    条件数是「成组共线」的另一个视角：两两 |ρ| 都不高、但 λmin 贴近 0 时，
    说明存在某个线性组合几乎恒定——这正是 VIF 想抓的病态。NaN 按 0 填、对角线置 1。
    """
    if corr is None or getattr(corr, "empty", True):
        return {"eigen_min": None, "eigen_max": None, "cond": None}
    corr_array = corr.to_numpy(dtype="float64") if isinstance(corr, pd.DataFrame) else np.asarray(corr, float)
    if corr_array.ndim != 2 or corr_array.shape[0] < 2:
        return {"eigen_min": None, "eigen_max": None, "cond": None}
    corr_array = np.where(np.isfinite(corr_array), corr_array, 0.0)
    np.fill_diagonal(corr_array, 1.0)
    eig = np.linalg.eigvalsh(corr_array)
    lo, hi = float(eig[0]), float(eig[-1])
    cond = float(np.sqrt(hi / lo)) if lo > 1e-12 else float("inf")
    return {"eigen_min": round(lo, 6), "eigen_max": round(hi, 6),
            "cond": (round(cond, 4) if np.isfinite(cond) else None)}


def _rho_of(corr: Any, fid: str, other: str) -> float:
    """相关矩阵取格子；缺键/NaN 一律返回 NaN（调用方按「无法判定」处理）。"""
    try:
        rho_value = corr.loc[fid, other]
    except (KeyError, TypeError):
        return float("nan")
    return float(rho_value) if pd.notna(rho_value) else float("nan")


def factor_corr_filter(corr: Any, ids: Sequence[str],
                       icir_map: Mapping[str, float],
                       pinned: Any = None, threshold: Any = None,
                       pinned_threshold: Any = None,
                       staged_drop_tag: str = "corr_pair"
                       ) -> Tuple[List[str], List[dict]]:
    """**多因子去冗余贪心**（任意相关矩阵 + |ICIR| 排序键，选股与择时共用）。

    2026-11-20 起选股侧有两处调用，差别只在**输入矩阵**与**淘汰标签**：
      · 第 4 阶段第 1 步「因子值相关」= 同日截面因子值相关阵（`xsec_corr_mean`）；
      · 第 4 阶段第 2 步「因子 IC 相关」= IC 序列之间的相关阵（`s4_group_filter.ic_corr`）。
    两者共用本函数，靠 `staged_drop_tag` 区分明细里的淘汰来源。

    合并前的两步——「基底相关」（候选 vs 一个指定基底）与「候选间贪心」——在数学上
    等价于同一次贪心：保留集初始 = `[pinned]`（可空、永不淘汰），候选按 |ICIR| 降序
    逐个与保留集**全体**比 |ρ|，≥ 门槛即淘汰。等价性（决定了合并后结果逐位不变）：

      · 被 pinned 淘汰的候选不进保留集，不影响后续候选的比较；
      · 未被 pinned 淘汰的候选与 pinned 的 |ρ| 已 < 门槛，再比一次不会命中；
      · 候选的相对顺序与保留集成员只由同一个排序键（|ICIR| 降序）决定。

    参数
      corr             : 相关矩阵（index/columns = factor_id；可含 pinned）
      ids              : 候选因子 id（**不含** pinned；顺序无关，函数内按 |ICIR| 降序重排）
      icir_map         : {factor_id: ICIR}；排序键 = |ICIR| 降序（缺失按 0）
      pinned           : 基底因子；None / "" 时退化为纯贪心（无基底）
      threshold        : 候选与**保留集**的 |ρ| 淘汰线；None = 不淘汰（inf）
      pinned_threshold : 与 pinned 比较时的门槛；None = 沿用 threshold。择时侧有自己的
                         seed 门槛，传它即可保持合并前的行为
      staged_drop_tag  : 候选间淘汰写进 `staged_drop` 的标签（缺省 `"corr_pair"`；
                         IC 相关步传 `"ic_corr_pair"`，使明细能区分淘汰发生在哪一步）

    返回 (keep, rows)
      keep : 候选保留集（**不含 pinned**，顺序 = 入选顺序）。调用方需要「保留集 + 基底」
             作为 VIF 基准时自行前置 pinned
      rows : 明细行——**含 pinned 行**（`role="seed"`、`keep=True`、`dropped_by=""`）
             与候选行（`role="base"`）。列
             `factor_id / role / keep / icir / rho_to_pinned / dropped_by / corr / staged_drop`
             `staged_drop ∈ {"corr_seed"（被 pinned 剔）, <staged_drop_tag>（被候选剔）, ""}`；
             `dropped_by` = 第一个命中的对手因子，`corr` = 与它的 |ρ|；
             `rho_to_pinned` = 与基底的 |ρ|（未命中者也留档，供报告审计）。

    `pinned` 在候选列表里时会被跳过（不允许自我比较），但仍作为保留集首成员参与后续比较。
    """
    pinned = str(pinned) if pinned else ""
    thr = float("inf") if threshold is None else float(threshold)
    pin_thr = thr if pinned_threshold is None else float(pinned_threshold)
    tag = str(staged_drop_tag or "corr_pair")
    ordered = sorted([str(factor_id) for factor_id in ids],
                     key=lambda factor_id: -abs(float(icir_map.get(factor_id, 0.0) or 0.0)))

    rows = []
    if pinned:
        _ic = icir_map.get(pinned)
        rows.append({"factor_id": pinned, "role": "seed", "keep": True,
                     "icir": (round(float(_ic), 4)
                              if _ic is not None and np.isfinite(float(_ic)) else ""),
                     "dropped_by": "", "corr": "", "staged_drop": ""})

    keep = []
    for fid in ordered:
        if pinned and fid == pinned:
            continue
        # 与基底的 |ρ|（不论是否命中都留档：报告要能回答「入选因子离基底多远」）
        rho_pin = _rho_of(corr, fid, pinned) if pinned else float("nan")
        dropped_by, corr_v, stage = "", "", ""
        for factor_key in ([pinned] if pinned else []) + keep:
            rho_value = _rho_of(corr, fid, factor_key)
            if np.isfinite(rho_value) and abs(rho_value) >= (pin_thr if factor_key == pinned else thr):
                dropped_by = factor_key
                corr_v = round(float(rho_value), 4)
                stage = "corr_seed" if factor_key == pinned else tag
                break
        rows.append({"factor_id": fid, "role": "base", "keep": not dropped_by,
                     "icir": round(float(icir_map.get(fid, float("nan"))), 4),
                     "rho_to_pinned": (round(float(rho_pin), 4)
                                       if np.isfinite(rho_pin) else ""),
                     "dropped_by": dropped_by, "corr": corr_v,
                     "staged_drop": stage})
        if not dropped_by:
            keep.append(fid)
    return keep, rows


def _vif_to_map(vif: Any) -> Dict[str, float]:
    """VIF 入参归一：DataFrame(factor_id, vif) / dict → {factor_id: vif}（只留有限值）。"""
    if vif is None:
        return {}
    if isinstance(vif, pd.DataFrame):
        return {str(vif_row["factor_id"]): float(vif_row["vif"]) for _, vif_row in vif.iterrows()
                if pd.notna(vif_row.get("vif")) and np.isfinite(float(vif_row["vif"]))}
    out = {}
    for factor_key, vif_value in dict(vif).items():
        if vif_value is None:
            continue
        try:
            factor_id = float(vif_value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(factor_id):
            out[str(factor_key)] = vif_value
    return out


def apply_vif(keep: Sequence[str], rows: Sequence[Any], vif: Any = None,
              vif_threshold: Any = None, recompute: Any = None,
              pinned: Any = None) -> Dict[str, float]:
    """**第 2 步 · 成组共线**：递归剔除——每剔一个**重算子集 VIF**，直到全部低于门槛。

    为什么必须在这一步而不是更早：VIF_j 是「因子 j 对其余因子回归」的 R²，其余因子里只要
    还留着一对完全共线（|ρ|=1），整张相关阵就奇异，所有 VIF 一起触顶、等于没有区分度。
    因此调用方应在相关去冗余的保留集（+ 基底）上重算 VIF 再调本函数。

    **为什么是递归而不是「按首轮 VIF 一次剔一批」**（2026-11-07 改口径）：VIF 是相对**当前这
    一组**因子算的，剔掉一个因子后其余因子的 VIF 会下降；按首轮 VIF 一次性剔到低于门槛会多剔。
    业界同口径实现都是「剔最高者 → 重算 → 重复，直到没有变量超阈值」：
      · R `usdm::vifstep`：exclude one with highest VIF (greater than threshold),
        repeat the procedure until no variables with VIF greater than th remains；
      · R `collinear::vif_select`：applies a recursive algorithm to remove variables
        with a VIF higher than a given threshold（参数 `max_vif`）。
    两者都**没有**「单次最多剔几个」的参数——本项目旧字段 `vif_max_drop` 是自造护栏，已下线。

    参数
      keep          : 相关去冗余的保留集（**不含**基底；会被就地剔除，返回新列表）
      rows          : 明细行（回填 `vif` 列；被剔者写 `staged_drop="vif"` / `dropped_by="vif"`）
      vif           : 首轮 VIF，{factor_id: vif} 或含 factor_id/vif 两列的 DataFrame
      vif_threshold : **唯一门槛**；None = 跳过该层（只回填 VIF 数值）
      recompute     : 可选回调 `recompute(ids) -> {factor_id: vif}`，`ids` = 当前保留集 + `pinned`
                      （基准必须与首轮一致，否则 VIF 不可比）。为 None 时退化为「按首轮 VIF
                      排序剔到全部低于门槛」，便于单测与「只有一张快照 VIF」的场景
      pinned        : 基底因子 id：进 VIF 基准、**永不参与剔除**

    返回 (keep, rows, meta)，meta = {
      "rounds"        : 实际重算轮数（0 = 首轮即达标，没花重算钱）,
      "final_max_vif" : 最终保留集（含基底）的最大 VIF（报告用）,
      "stopped_at_min": 是否因「只剩 1 个」而带着超阈值因子停下（说明下方护栏生效）,
    }

    **「只剩 1 个就停」是工程护栏，不是统计口径**：剔空会让下游无因子可合成，宁可留一个超阈值
    因子并在报告里标出来（`stopped_at_min=True`），也不要静默清空。
    """
    vif_map = _vif_to_map(vif)
    keep = list(keep)
    pinned = str(pinned) if pinned else ""
    alive = set(keep) | ({pinned} if pinned else set())
    _by_id = {str(vif_row["factor_id"]): vif_row for vif_row in rows}

    def _fill(alive_ids: Any) -> None:
        for row in rows:
            if str(row["factor_id"]) not in alive_ids:
                continue
            vif_value = vif_map.get(str(row["factor_id"]), float("nan"))
            row["vif"] = round(float(vif_value), 6) if np.isfinite(vif_value) else ""

    def _max_of(ids: Sequence[str]) -> Optional[float]:
        vals = [vif_map[factor_id] for factor_id in ids if np.isfinite(vif_map.get(factor_id, float("nan")))]
        return max(vals) if vals else None

    def _final_map(ids: Sequence[str]) -> Dict[str, float]:
        return {factor_id: round(float(vif_map[factor_id]), 6) for factor_id in ids
                if np.isfinite(vif_map.get(factor_id, float("nan")))}

    _fill(alive)
    meta = {"rounds": 0, "final_max_vif": None, "final_vif": {},
            "stopped_at_min": False}
    if vif_threshold is None or not keep:
        meta["final_max_vif"] = _max_of(list(alive))
        meta["final_vif"] = _final_map(list(alive))
        return keep, rows, meta

    thr = float(vif_threshold)
    stopped_at_min = False
    while True:
        finite = [factor_id for factor_id in keep if np.isfinite(vif_map.get(factor_id, float("nan")))]
        if not finite:
            break                                   # 没有可判定的 VIF → 不剔
        worst = max(finite, key=lambda factor_id: vif_map[factor_id])
        if vif_map[worst] < thr:
            break                                   # 全部达标
        if len(keep) <= 1:
            stopped_at_min = True                   # 护栏：不剔空
            break
        keep.remove(worst)
        row = _by_id.get(worst)
        if row is not None:
            row["keep"] = False
            row["dropped_by"] = "vif"
            row["staged_drop"] = "vif"
            row["vif"] = round(float(vif_map[worst]), 6)
        if recompute is None:
            continue                                # 无重算能力：按首轮 VIF 继续排序剔
        new_map = _vif_to_map(recompute(list(keep) + ([pinned] if pinned else [])))
        meta["rounds"] += 1
        if not new_map:
            vif_map = {}
            break
        vif_map = new_map
        alive = set(keep) | ({pinned} if pinned else set())
        _fill(alive)
    alive = set(keep) | ({pinned} if pinned else set())
    meta["final_max_vif"] = _max_of(list(alive))
    meta["final_vif"] = _final_map(list(alive))
    meta["stopped_at_min"] = stopped_at_min
    return keep, rows, meta

def vif_from_corr(corr: pd.DataFrame) -> pd.Series:
    """**整段相关阵**的 VIF = `pinv(corr)` 对角线（与 `xsec_vif` 的 VIF 定义一致：`1/(1-R²)`）。

    与 `xsec_vif` / `xsec_vif_rows` 的分工（**不合并**）：
    * `xsec_vif*`：选股口径，**逐日截面**相关再对期取统计（池内有横截面）；
    * `vif_from_corr`：择时口径，因子实例即「股票」，直接在**整段时序**相关阵上算 VIF。

    **健壮性（2026-11-05，随择时 `_vif_from_corr` 一并上提）**：折内子矩阵里若存在
    「全 NaN 列」（该实例在训练窗内无有效值，如尚未发布的社融 / 信用利差）或零方差列，
    `corr` 会出现 NaN，`np.linalg.pinv` 直接抛 `LinAlgError: SVD did not converge`，
    整条 WFO 中断。这里先把非有限值归零、对角线置 1（语义 = 「该实例与其它实例无线性关系」），
    让共线步骤照常给出 VIF；真正的淘汰仍由 `apply_vif` 门槛与上游 ①IC 决定，
    不在这里静默放宽判定。
    """
    if corr.empty:
        return pd.Series(dtype="float64")
    corr_array = corr.to_numpy(dtype="float64")
    if not np.isfinite(corr_array).all():
        corr_array = np.nan_to_num(corr_array, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr_array, 1.0)
    try:
        inv = np.linalg.pinv(corr_array)
    except np.linalg.LinAlgError:          # 极端病态矩阵：退化为「无共线」（VIF=1）
        return pd.Series(1.0, index=corr.columns, dtype="float64")
    diag = np.nan_to_num(np.diag(inv), nan=1.0, posinf=VIF_PERFECT, neginf=1.0)
    return pd.Series(np.clip(diag, 1.0, VIF_PERFECT), index=corr.columns, dtype="float64")


# 自检不在本模块：2026-11-02 起 `src/` 不保留自检代码，断言见 `test/equity_selection/multifactor/test_collinearity.py`。
