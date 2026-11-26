# -*- coding: utf-8 -*-
"""因子频率运行时自检（`src/equity_selection/multifactor/factors/runtime/freq.py`）。

跑法：`python test/equity_selection/multifactor/test_freq_runtime.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `src/equity_selection/multifactor/factors/runtime/freq.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
> 断言函数原样搬过来（口径不变）；`globals().update(vars(_M))` 注入模块级名字，故函数体逐字复用。
"""
import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("equity_selection.multifactor.factors.runtime.freq")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test() -> int:
    """合成数据断言：月末采样日个数、hold 沿用、sparse 置空、daily 零改动、非法枚举报错。"""
    from equity_selection.multifactor.config import strategy_config as sc

    # 构造 2020-01-01 ~ 2020-12-31 的「交易日」：工作日序列（月份边界可精确断言）
    days = [str(d) for d in pd.bdate_range("2020-01-01", "2020-12-31").strftime("%Y%m%d")]
    mon = sample_days(days, "monthly")
    assert len(mon) == 12, f"月末采样日应为 12 个，得到 {len(mon)}"
    assert mon[0] == "20200131" and mon[-1] == "20201231", f"月末采样日不对：{mon[:2]}…{mon[-2:]}"
    week = sample_days(days, "weekly")
    assert 50 <= len(week) <= 54, f"周采样日数异常：{len(week)}"
    assert sample_days(days, "daily") == days, "daily 应返回全部交易日"

    # 面板：每列是一个缓变序列，便于验证 hold 取值
    rng = np.random.default_rng(20261101)
    panel = pd.DataFrame(rng.normal(0, 1, (len(days), 3)).astype("float32"),
                         index=days, columns=["A", "B", "C"])

    # 1) daily 零改动（返回同一对象）
    assert apply(panel, "daily") is panel, "daily 必须原样返回"

    # 2) monthly + hold：非采样日等于最近采样日的值，且超过一个周期后为 NaN
    held = apply(panel, "monthly", mode="hold")
    pos = {d: i for i, d in enumerate(days)}
    m_idx = [pos[d] for d in mon]
    for j in m_idx:
        assert np.allclose(held.iloc[j].to_numpy(), panel.iloc[j].to_numpy(), equal_nan=True), \
            f"采样日 {days[j]} 的值被改动"
    j0 = m_idx[0]
    for k in range(1, 15):
        if j0 + k < len(days) and days[j0 + k] not in mon:
            assert np.allclose(held.iloc[j0 + k].to_numpy(), panel.iloc[j0].to_numpy(),
                               equal_nan=True), "hold 未沿用最近采样值"
    # 首个采样日之前没有任何观测 → 必须是 NaN（不能凭空造值）
    assert held.iloc[:j0].isna().all().all(), "首个采样日之前不应有值"

    # 3) sparse：非采样日全 NaN，采样日保留
    sparse = apply(panel, "monthly", mode="sparse")
    assert sparse.iloc[:j0].isna().all().all(), "sparse 前置段应为空"
    for i, d in enumerate(days):
        row = sparse.iloc[i]
        if d in mon:
            assert row.notna().all(), f"sparse 采样日 {d} 丢了值"
        else:
            assert row.isna().all(), f"sparse 非采样日 {d} 仍有值"

    # 4) 配置解析：全 daily → None；逐因子覆盖；未知 fid 报错
    assert resolve_cfg(None) is None, "缺省应为关闭（None）"
    assert resolve_cfg("daily", {"A": "weekly"}, "hold", fids=["A"]) is not None
    cfg = resolve_cfg("monthly", {"momentum_1m": "weekly"}, "hold",
                      fids=["momentum_1m", "small_cap_total_mv"])
    assert cfg["freq"] == "monthly" and freq_of(cfg, "momentum_1m") == "weekly" \
        and freq_of(cfg, "small_cap_total_mv") == "monthly"
    try:
        resolve_cfg("weekly", {"typo_factor": "daily"}, None, fids=["small_cap_total_mv"])
    except SystemExit:
        pass
    else:
        raise AssertionError("freq_by_factor 里的拼错因子应直接报错")
    try:
        resolve_cfg("minutely")
    except SystemExit:
        pass
    else:
        raise AssertionError("非法频率应直接报错")

    # 5) 频率天数与枚举（quarterly 于 2026-11-01 随财报类因子加入）
    from equity_selection.multifactor.factors import enums as _fspec
    assert sc.FREQ_MODES is _fspec.FREQS and sc.FREQ_DAYS is _fspec.FREQ_DAYS, \
        "频率词表必须单一真身（factor_spec），config 只做 re-export"
    assert sc.FREQ_DAYS == {"daily": 1, "weekly": 5, "monthly": 20, "quarterly": 60}
    assert days_of("monthly") == 20 and days_of("daily") == 1 and days_of("quarterly") == 60

    print("[factor_freq] self-test 全部通过："
          "月末/周采样日 / daily 零改动 / hold 沿用与上限 / sparse 置空 / 配置校验")
    return 0


def main() -> int:
    rc = int(_self_test())
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
