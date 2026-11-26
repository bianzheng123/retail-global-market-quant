# -*- coding: utf-8 -*-
"""因子统计自检（`src/equity_selection/multifactor/s5_composite/factor_stats.py`）。

跑法：`python test/equity_selection/multifactor/test_factor_stats.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `src/equity_selection/multifactor/s5_composite/factor_stats.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
> 断言函数是原样搬过来的（口径不变）；本文件用 `globals().update(vars(_M))` 把被检模块的
> 全部模块级名字（含 `np` / `pd` 与私有辅助函数）注入命名空间，故函数体可以逐字复用。
"""
import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("equity_selection.multifactor.s5_composite.factor_stats")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test() -> int:
    """口径守卫（不依赖真实数据）。返回 0=全绿，1=有断言失败。"""
    fails = []

    def chk(name, cond, detail=""):
        if not cond:
            fails.append(f"{name} {detail}")
        print(f"  {'✓' if cond else '✗'} {name}{(' ' + detail) if detail else ''}")

    print("[factor-stats] self-test")
    rng = np.random.default_rng(11)

    # ① 月频：年化 = 月均β×12、波动 = std×√12（逐位对齐用户口径）
    idx = [f"{y}{m:02d}{d:02d}" for y in (2020, 2021) for m in range(1, 13) for d in (10, 20)]
    beta = pd.DataFrame({"f1": rng.normal(0.01, 0.05, len(idx)),
                         "f2": rng.normal(0.00, 0.02, len(idx))}, index=idx)
    st = factor_stats(["f1", "f2"], beta, obs="monthly").set_index("factor_id")
    m = to_observation(beta, "monthly")["f1"]
    TOL = 1e-6                                   # 落盘值保留 6 位小数，容差按同位取
    chk("annual_return = 月均β×12",
        abs(st.loc["f1", "ann_return"] - float(m.mean()) * 12) < TOL,
        f"{st.loc['f1', 'ann_return']:.6f} vs {float(m.mean()) * 12:.6f}")
    chk("annual_vol = std(月β)×√12",
        abs(st.loc["f1", "ann_vol"] - float(m.std(ddof=1)) * np.sqrt(12)) < TOL)
    chk("ir = ann_return / ann_vol",
        abs(st.loc["f1", "ir"] - st.loc["f1", "ann_return"] / st.loc["f1", "ann_vol"]) < 1e-5)

    # ② 日频口径用 ×252 / ×√252（与月频可互证量级，但**不可混用**）
    #    日频要求 >= 120 期观测，所以这里单独造一条 300 天的序列
    d_idx = pd.bdate_range("2022-01-03", periods=300).strftime("%Y%m%d")
    beta_d = pd.DataFrame({"f1": rng.normal(0.002, 0.05, len(d_idx))}, index=d_idx)
    st_d = factor_stats(["f1"], beta_d, obs="daily").set_index("factor_id")
    chk("daily: ann_return = 日均β×252",
        abs(st_d.loc["f1", "ann_return"] - float(beta_d["f1"].mean()) * 252) < TOL,
        f"{st_d.loc['f1', 'ann_return']:.6f} vs {float(beta_d['f1'].mean()) * 252:.6f}")

    # ③ 月频聚合是「月内复利」而不是取末值
    g = pd.Series({"20200110": 0.10, "20200120": 0.10}, dtype=float)
    m1 = to_observation(pd.DataFrame({"f": g}), "monthly")["f"].iloc[0]
    chk("月内复利 ∏(1+β)−1", abs(m1 - 0.21) < 1e-12, f"{m1:.6f}")

    # ④ 短样本 → 统计量 NaN（不拿几个点算年化），但 n_obs 仍如实记录
    short = beta.iloc[:5]
    st_s = factor_stats(["f1"], short, obs="daily").set_index("factor_id")
    chk("短样本 ann_return = NaN 且 n_obs 如实",
        np.isnan(st_s.loc["f1", "ann_return"]) and int(st_s.loc["f1", "n_obs"]) == 5,
        f"n_obs={int(st_s.loc['f1', 'n_obs'])}")

    # ⑤ 对照因子自己：corr_anchor=1、vif_anchor=NaN（VIF 对自己无意义）
    st_anchor = factor_stats(["f1", "f2"], beta, anchor_id="f1", obs="monthly") \
        .set_index("factor_id")
    chk("anchor 自己 corr=1 / vif=NaN",
        abs(st_anchor.loc["f1", "corr_anchor"] - 1.0) < 1e-12
        and np.isnan(st_anchor.loc["f1", "vif_anchor"]))

    # ⑥ 风险贡献：单因子 = 1；等权两因子相关为 0 时各 1/2
    one = factor_stats(["f1"], beta, obs="monthly").set_index("factor_id")
    chk("单因子风险贡献 = 1", abs(one.loc["f1", "risk_contrib_share"] - 1.0) < 1e-9)
    # 两列**同方差且不相关** → 等权下风险贡献各 1/2（先标准化再喂，避免样本方差抖动干扰断言）
    i_idx = pd.bdate_range("2022-01-03", periods=300).strftime("%Y%m%d")
    indep = pd.DataFrame(rng.normal(0, 0.03, (len(i_idx), 2)), columns=["a", "b"], index=i_idx)
    indep = (indep - indep.mean()) / indep.std(ddof=1)
    two = factor_stats(list(indep.columns), indep, obs="daily").set_index("factor_id")
    chk("两同方差独立因子等权风险贡献 ≈ 1/2",
        bool(np.allclose(two["risk_contrib_share"].to_numpy(dtype=float), 0.5, atol=0.03)),
        str(np.round(two["risk_contrib_share"].to_numpy(dtype=float), 4)))

    # ⑦ 最大回撤：单调上涨 → 0；先涨后腰斩 → −50%
    chk("单调上涨回撤 = 0", abs(max_drawdown(np.array([0.01] * 10))) < 1e-12)
    chk("腰斩回撤 = −50%", abs(max_drawdown(np.array([1.0, -0.5])) + 0.5) < 1e-12)

    if fails:
        print(f"[factor-stats] ✗ {len(fails)} 项失败：" + "; ".join(fails))
        return 1
    print("[factor-stats] ✓ 全部通过")
    return 0


def main() -> int:
    return int(_self_test())


if __name__ == "__main__":
    raise SystemExit(main())
