# -*- coding: utf-8 -*-
"""共线检测（帧相关算子 / VIF / 条件数 / 因子值相关与 IC 相关贪心）自检。

被测实现：`src/common/factor_operator/collinearity.py`。

跑法：`python test/equity_selection/multifactor/test_collinearity.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `s4_group_filter/collinearity.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
> 2026-11-07 第 1 步「基底相关 + 候选间贪心」合并为 `factor_corr_filter`，本文件新增
> **新旧等价性断言**（旧两步参考实现 == 新一函数，逐位比较 keep 与候选行）。
"""
import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("common.factor_operator.s4_group_filter.collinearity")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _old_two_step_keep(corr, ids, icir_map, pinned, thr):
    """合并前的两步参考实现（仅供等价性断言，不参与生产路径）。

    第 1 步：候选与 pinned 的 |ρ| ≥ thr 淘汰；第 2 步：存活候选按 |ICIR| 降序贪心，
    与**已入选候选**（不含 pinned）|ρ| ≥ thr 淘汰。
    """
    ordered = sorted([str(f) for f in ids],
                     key=lambda f: -abs(float(icir_map.get(f, 0.0) or 0.0)))
    keep1 = []
    for fid in ordered:
        rho = _rho_of(corr, fid, pinned) if pinned else float("nan")
        if pinned and np.isfinite(rho) and abs(rho) >= thr:
            continue
        keep1.append(fid)
    keep2 = []
    for fid in keep1:
        hit = ""
        for k in keep2:
            r = _rho_of(corr, fid, k)
            if np.isfinite(r) and abs(r) >= thr:
                hit = k
                break
        if not hit:
            keep2.append(fid)
    return keep2


def _self_test() -> int:
    """共线检测的口径守卫（不依赖真实数据）。

    断言：① 完全重复因子 ρ=1、VIF 触顶、条件数退化；② 正交因子 VIF≈1；
    ③ 因子相关贪心：pinned 首锚先剔（corr_seed）、候选间冗余（corr_pair）、
       无 pinned 退化为纯贪心、pinned 行出现在明细里且永不淘汰；
    ④ 新函数与合并前两步**逐位等价**（keep 与 rows 的淘汰原因都一致）；
    ⑤ VIF 层**递归剔除**（每剔一个重算子集 VIF，直到全部 < 门槛；只剩 1 个时护栏停下）；
    ⑥ 全 NaN 列不崩、不产生 Infinity/NaN 外泄。
    """
    rng = np.random.default_rng(11)
    T, N = 60, 200
    idx = pd.MultiIndex.from_product(
        [[f"d{i:03d}" for i in range(T)], [f"s{j}" for j in range(N)]])
    size = rng.standard_normal(T * N)
    orth = rng.standard_normal(T * N)
    orth2 = rng.standard_normal(T * N)
    long = pd.DataFrame({
        "small_cap_total_mv": size,
        "dup": size * 3.0 + 1.0,        # 与基底完全共线（秩相同）
        "orth": orth,
        "orth2": orth2,
        "dead": np.full(T * N, np.nan),  # 全 NaN 列
    }, index=idx)
    ok = True

    corr, n_dates = xsec_corr_mean(long, min_overlap_stocks=30)
    if n_dates != T:
        print(f"[self-test] ✗ xsec_corr_mean 有效期数应为 {T}，实际 {n_dates}")
        ok = False
    if not (abs(float(corr.loc["small_cap_total_mv", "dup"]) - 1.0) < 1e-5):
        print(f"[self-test] ✗ 完全重复因子 ρ 应为 1，实际 {corr.loc['small_cap_total_mv', 'dup']}")
        ok = False
    if abs(float(corr.loc["small_cap_total_mv", "orth"])) > 0.3:
        print(f"[self-test] ✗ 独立因子 ρ 应接近 0，实际 {corr.loc['small_cap_total_mv', 'orth']}")
        ok = False
    if not np.isnan(float(corr.loc["dead", "small_cap_total_mv"])):
        print("[self-test] ✗ 全 NaN 列的相关应是 NaN（不能伪造成 1）")
        ok = False

    # 并行口径守卫（2026-11-01）：`workers>1` 只改「哪些进程算哪一天」，不改任何数值——
    # 主进程按日序累加，所以结果必须与串行**逐位一致**。这里用 fork 池实跑一次。
    corr_par, n_par = xsec_corr_mean(long, min_overlap_stocks=30, workers=2)
    if n_par != n_dates or not corr_par.equals(corr):
        print(f"[self-test] ✗ 并行 xsec_corr_mean 与串行不一致"
              f"（n_dates {n_par} vs {n_dates}）")
        ok = False

    vif_df, n_vif, n_perfect = xsec_vif(long, min_overlap_stocks=30, min_n=30)
    vif = {str(r["factor_id"]): r["vif"] for _, r in vif_df.iterrows()}
    if not (np.isfinite(vif["dup"]) and vif["dup"] >= 1e5):
        print(f"[self-test] ✗ 完全共线因子 VIF 应触顶，实际 {vif['dup']}")
        ok = False
    if n_perfect < 1:
        print("[self-test] ✗ 应至少有一个奇异日被记为 perfect")
        ok = False
    # 正交因子的 VIF 必须≈1 —— 但只能在「无完全共线对」的子集上验，因为单日相关阵一旦含有
    # dup↔small_cap_total_mv 这种完全共线对，整矩阵奇异会把所有因子的 VIF 一起抬到上限（口径使然）。
    vif2_df, _, n_perfect2 = xsec_vif(long[["small_cap_total_mv", "orth"]], min_overlap_stocks=30, min_n=30)
    vif2 = {str(r["factor_id"]): r["vif"] for _, r in vif2_df.iterrows()}
    if n_perfect2 != 0:
        print(f"[self-test] ✗ 独立因子子集不应有奇异日，实际 {n_perfect2}")
        ok = False
    if not (np.isfinite(vif2["orth"]) and 0.5 <= vif2["orth"] <= 2.0):
        print(f"[self-test] ✗ 正交因子 VIF 应≈1，实际 {vif2['orth']}")
        ok = False
    if not np.isnan(float(vif["dead"])):
        print("[self-test] ✗ 全 NaN 列 VIF 应为 NaN")
        ok = False

    pair = ["small_cap_total_mv", "orth"]
    eig = eigen_cond(corr.loc[pair, pair])
    if eig["cond"] is None or eig["cond"] < 1.0:
        print(f"[self-test] ✗ 双因子条件数异常：{eig}")
        ok = False

    # ---- 第 1 步 · 因子相关：pinned 首锚先剔（corr_seed）----
    keep, rows = factor_corr_filter(corr, ["dup", "orth"], {"dup": 1.0, "orth": 0.5},
                                    pinned="small_cap_total_mv", threshold=0.5)
    if keep != ["orth"]:
        print(f"[self-test] ✗ 因子相关应保留 ['orth']（keep 不含基底），实际 {keep}")
        ok = False
    seed_row = next((r for r in rows if r["role"] == "seed"), None)
    if not seed_row or seed_row["factor_id"] != "small_cap_total_mv" or not seed_row["keep"]:
        print(f"[self-test] ✗ 明细里应有永不淘汰的基底行，实际 {seed_row}")
        ok = False
    dup_row = next(r for r in rows if r["factor_id"] == "dup")
    if dup_row["staged_drop"] != "corr_seed" or dup_row["dropped_by"] != "small_cap_total_mv":
        print(f"[self-test] ✗ dup 应被基底挡下，实际 {dup_row}")
        ok = False
    if dup_row["corr"] != 1.0 or dup_row["rho_to_pinned"] != 1.0:
        print(f"[self-test] ✗ dup 的 corr / rho_to_pinned 应为 1.0，实际 {dup_row}")
        ok = False

    # ---- 第 1 步 · 无 pinned：退化为纯 |ICIR| 降序贪心（corr_pair），且无 seed 行 ----
    _pair = pd.DataFrame([[1.0, 0.8], [0.8, 1.0]], index=["a", "b"], columns=["a", "b"])
    keep2, rows2 = factor_corr_filter(_pair, ["a", "b"], {"a": 1.0, "b": 0.5},
                                      threshold=0.7)
    if keep2 != ["a"]:
        print(f"[self-test] ✗ 候选间 |ρ|=0.8 应只留先入选者 a，实际 {keep2}")
        ok = False
    if any(r["role"] == "seed" for r in rows2):
        print("[self-test] ✗ 无基底时明细里不应有 seed 行")
        ok = False
    _b_row = next(r for r in rows2 if r["factor_id"] == "b")
    if _b_row["staged_drop"] != "corr_pair" or _b_row["dropped_by"] != "a":
        print(f"[self-test] ✗ b 应被 a 按 corr_pair 挡下，实际 {_b_row}")
        ok = False

    # ---- 第 2 步 · IC 相关：同一贪心，靠 staged_drop_tag 区分淘汰来源 ----
    keep_tag, rows_tag = factor_corr_filter(_pair, ["a", "b"], {"a": 1.0, "b": 0.5},
                                            threshold=0.8, staged_drop_tag="ic_corr_pair")
    if keep_tag != ["a"]:
        print(f"[self-test] ✗ IC 相关用例前置：应只留 a，实际 {keep_tag}")
        ok = False
    _tag_row = next((r for r in rows_tag if r["factor_id"] == "b"), None)
    if not _tag_row or _tag_row["staged_drop"] != "ic_corr_pair":
        print(f"[self-test] ✗ staged_drop_tag 应写进明细（期望 ic_corr_pair），实际 {_tag_row}")
        ok = False

    # ---- 第 2 步 · IC 相关：序列矩阵（全空列摘除 / 共同有效期不足 → NaN 放行）----
    from equity_selection.multifactor.s4_group_filter.ic_corr import ic_corr_matrix, run_ic_corr
    _days = [f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(40)]
    _rng = np.random.default_rng(7)
    _base = _rng.normal(size=len(_days))
    _ic_df = pd.DataFrame({
        "f1": _base,
        "f2": _base + _rng.normal(scale=0.05, size=len(_days)),   # 与 f1 高度同向
        "f3": _rng.normal(size=len(_days)),                        # 与 f1 无关
        "f4": np.full(len(_days), np.nan),                         # 整列无观测 → 应被摘除
    }, index=_days)
    _mat = ic_corr_matrix(_ic_df, ["f1", "f2", "f3", "f4"], min_overlap_periods=10)
    if "f4" in getattr(_mat, "columns", []):
        print("[self-test] ✗ 整列无 IC 观测的因子应从相关矩阵里摘除")
        ok = False
    if not (np.isfinite(_mat.loc["f1", "f2"]) and abs(_mat.loc["f1", "f2"]) > 0.8):
        print(f"[self-test] ✗ f1/f2 的 IC 序列相关应 > 0.8，实际 {_mat.loc['f1', 'f2']}")
        ok = False
    _keep_ic_t, _rows_ic_t, _mat_t, _meta_ic = run_ic_corr(
        _ic_df, ["f1", "f2", "f3"],
        {"f1": 1.0, "f2": 0.9, "f3": 0.5},
        {"ic_corr_threshold": 0.6, "min_overlap_periods": 10})
    if _keep_ic_t != ["f1", "f3"]:
        print(f"[self-test] ✗ IC 相关应保留 ['f1','f3']（f2 与 f1 同源），实际 {_keep_ic_t}")
        ok = False
    _ic_drop_row = next((r for r in _rows_ic_t if r["factor_id"] == "f2"), None)
    if not _ic_drop_row or _ic_drop_row["staged_drop"] != "ic_corr_pair" \
            or _ic_drop_row["dropped_by"] != "f1":
        print(f"[self-test] ✗ f2 应被 f1 按 ic_corr_pair 挡下，实际 {_ic_drop_row}")
        ok = False
    if _meta_ic["n_evaluated"] != 3:
        print(f"[self-test] ✗ n_evaluated 应为 3（f4 无观测不入矩阵），实际 {_meta_ic}")
        ok = False
    # 共同有效期数门槛拉到不可能满足 → 全 NaN = 无法判定 = 不淘汰
    _keep_nan, _rows_nan, _mat_nan, _meta_nan = run_ic_corr(
        _ic_df, ["f1", "f3"], {"f1": 1.0, "f3": 0.5},
        {"ic_corr_threshold": 0.6, "min_overlap_periods": 1000})
    if sorted(_keep_nan) != ["f1", "f3"]:
        print(f"[self-test] ✗ 共同有效期不足时应全部放行，实际 {_keep_nan}")
        ok = False
    if _meta_nan["n_drop"] != 0:
        print(f"[self-test] ✗ 无法判定不应记淘汰，实际 {_meta_nan}")
        ok = False

    # ---- 第 1 步 · pinned 为空串 / 全 NaN 列：不崩、不淘汰 ----
    keep3, rows3 = factor_corr_filter(corr, ["orth", "dead"], {"orth": 0.5, "dead": 0.4},
                                      pinned="", threshold=0.5)
    if keep3 != ["orth", "dead"] and sorted(keep3) != ["dead", "orth"]:
        print(f"[self-test] ✗ pinned 为空时应保留全部候选，实际 {keep3}")
        ok = False

    # ---- 等价性：新一函数 == 合并前两步（keep 与候选行逐位一致）----
    for _thr, _pin in ((0.5, "small_cap_total_mv"), (0.7, "small_cap_total_mv"), (0.5, ""), (1.0, "")):
        _ids = ["dup", "orth", "orth2"]
        _icir = {"dup": 1.0, "orth": 0.5, "orth2": 0.4}
        _k_new, _rows_new = factor_corr_filter(corr, _ids, _icir,
                                               pinned=_pin or None, threshold=_thr)
        _k_old = _old_two_step_keep(corr, _ids, _icir, _pin, _thr)
        if _k_new != _k_old:
            print(f"[self-test] ✗ 等价性失败（thr={_thr}, pinned={_pin or '无'}）："
                  f"new={_k_new} old={_k_old}")
            ok = False
            continue
        _cand_new = [r for r in _rows_new if r["role"] != "seed"]
        if len(_cand_new) != len(_ids):
            print(f"[self-test] ✗ 候选行数应为 {len(_ids)}，实际 {len(_cand_new)}")
            ok = False
        if [r["factor_id"] for r in _cand_new if r["keep"]] != _k_new:
            print("[self-test] ✗ 明细的 keep 行顺序与 keep 列表不一致")
            ok = False
        for _r in _cand_new:
            _hit = _r["staged_drop"]
            if bool(_hit) == bool(_r["keep"]):
                print(f"[self-test] ✗ keep 与 staged_drop 自相矛盾：{_r}")
                ok = False
            if _hit == "corr_seed" and not _pin:
                print(f"[self-test] ✗ 无基底却出现 corr_seed：{_r}")
                ok = False

    # ---- 第 3 步 · VIF 层：**递归剔除**（每剔一个重算，直到全部 < 门槛；至少留 1 个）----
    keep4, rows4 = factor_corr_filter(corr, ["orth", "orth2"],
                                      {"orth": 0.5, "orth2": 0.4}, threshold=0.5)
    for _r in rows4:
        _r.setdefault("vif", "")
    if len(keep4) != 2:
        print(f"[self-test] ✗ VIF 用例前置：相关层应保留 orth/orth2，实际 {keep4}")
        ok = False

    # (a) 有 recompute：首轮 orth=12 / orth2=11 都超 10 → 剔最高者 orth → 重算降到 2 → 停
    def _rc(ids):
        return {"orth2": 2.0} if "orth" not in ids else {"orth": 12.0, "orth2": 11.0}

    keep5, rows5, meta5 = apply_vif(list(keep4), [dict(r) for r in rows4],
                                    vif={"orth": 12.0, "orth2": 11.0},
                                    vif_threshold=10.0, recompute=_rc)
    if keep5 != ["orth2"]:
        print(f"[self-test] ✗ 递归剔除应只剔首轮 VIF 最高的 orth，实际 {keep5}")
        ok = False
    if meta5["rounds"] != 1:
        print(f"[self-test] ✗ 应重算 1 轮，实际 {meta5}")
        ok = False
    if next(r for r in rows5 if r["factor_id"] == "orth")["vif"] != 12.0:
        print("[self-test] ✗ 被剔因子应记「被剔当轮」的 VIF（12.0）")
        ok = False
    if next(r for r in rows5 if r["factor_id"] == "orth2")["vif"] != 2.0:
        print("[self-test] ✗ 保留因子应记最终一轮重算后的 VIF（2.0）")
        ok = False

    # (b) 无 recompute + 两个都超线：剔到只剩 1 个就停（护栏，防剔空导致下游断链）
    keep6, _rows6, meta6 = apply_vif(list(keep4), [dict(r) for r in rows4],
                                     vif={"orth": 12.0, "orth2": 11.0},
                                     vif_threshold=10.0)
    if keep6 != ["orth2"] or not meta6["stopped_at_min"]:
        print(f"[self-test] ✗ 无重算时应剔到只剩 1 个并置 stopped_at_min，实际 {keep6} / {meta6}")
        ok = False

    # (c) 首轮即全部达标：不剔、不重算
    keep7, _rows7, meta7 = apply_vif(list(keep4), [dict(r) for r in rows4],
                                     vif={"orth": 3.0, "orth2": 2.0}, vif_threshold=10.0)
    if keep7 != list(keep4) or meta7["rounds"] != 0:
        print(f"[self-test] ✗ 全部达标时不应剔除/重算，实际 {keep7} / {meta7}")
        ok = False

    print("[self-test] ✓ 共线检测（相关算子 / VIF / 条件数 / 因子相关贪心 / 新旧等价）自检通过"
          if ok else "[self-test] 失败")
    return 0 if ok else 1


def main() -> int:
    return int(_self_test())


if __name__ == "__main__":
    raise SystemExit(main())
