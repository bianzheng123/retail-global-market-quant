# -*- coding: utf-8 -*-
"""因子预处理自检（`src/equity_selection/multifactor/s2_preprocess/preprocess_core.py`）。

跑法：`python test/equity_selection/multifactor/test_preprocess.py`（本目录不放 `__init__.py`）。

> 2026-11-02 从 `s2_preprocess/core.py::_self_test` 迁移至此：`src/` 不再保留任何自检代码。
> 2026-11-07：行业中性下线（只保留市值中性）；`preprocess` 合并为唯一真身、缺键即报错。
> 2026-11-16：行业中性以**申万一级 PIT 归属**恢复（`neutralize: {size: bool, industry: bool}`）。

断言（合成数据）：
  1. MAD 去极值：注入 100 倍极端值应被 clip 到 `med ± k·MAD_TO_SIGMA·MAD`
  2. 市值中性：`y = 0.7x + 噪声` 的残差应与 x 近似正交
  3. 行业中性：组内残差均值≈0；无行业归属 / 组内不足 `min_group` 的格保持原值（并计数）
  4. as-of 展开：`out_date` **当天**已不属于旧行业（半开区间 `[in_date, out_date)`）
  5. NaN 不被填充（含全 NaN 行）
  6. 关闭时零改动（返回同一对象）
  7. 唯一形态：`resolve_train_cfg({})` = train.yaml::preprocess；显式 null = 全关
  8. 契约：键集缺一/多一、旧列表写法、子键缺失、非布尔、`min_group < 2` 都当场报错；
     `industry: true` 但行业表缺失 → 报错里给可复制的补数命令
  9. 实验级中性覆盖：`preprocess.neutralize` 只翻 `enabled` 布尔、`null` 不覆盖、
     不写时零拷贝返回入参、非法键/非布尔当场报错
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402
from equity_selection.multifactor.s2_preprocess import preprocess_context as ctx_mod  # noqa: E402
from equity_selection.multifactor.s2_preprocess.preprocess_core import (  # noqa: E402
    MAD_TO_SIGMA, apply, config_of, industry_neutral_rows, merge_override,
    needs_industry, needs_size, normalize_override, resolve_table, size_neutral_rows,
    summary, winsorize_rows,
)


def _expect_exit(fn, want: str, what: str) -> None:
    """调用必须 SystemExit 且错误信息含 `want`（错误信息要可执行，不能只说「非法」）。"""
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        if want not in msg:
            raise AssertionError(f"{what} 的报错没提到 {want!r}：{msg}") from None
        return
    raise AssertionError(f"{what} 未被拒绝")


def _asof_case() -> None:
    """as-of 半开区间：`out_date` 当天必须已切到新行业。"""
    long = pd.DataFrame({
        "ts_code": ["000001.SZ", "000001.SZ"],
        "l1_code": ["801010.SI", "801020.SI"],
        "l3_code": ["850101.SI", "850201.SI"],
        "in_date": ["20260101", "20260110"],
        "out_date": ["20260110", None],
    })
    days = ["20260109", "20260110", "20260111"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sw.parquet")
        long.to_parquet(path, index=False)
        import data.store.paths as data_paths
        original = data_paths.SW_INDUSTRY_MEMBER
        data_paths.SW_INDUSTRY_MEMBER = path
        try:
            panel = ctx_mod.industry_code_panel(days, ["000001.SZ", "600000.SH"])
        finally:
            data_paths.SW_INDUSTRY_MEMBER = original
    assert panel.loc["20260109", "000001.SZ"] != panel.loc["20260110", "000001.SZ"], \
        "out_date 当天没有切到新行业（半开区间写错）"
    assert panel.loc["20260110", "000001.SZ"] == panel.loc["20260111", "000001.SZ"], \
        "in_date 生效日不对"
    assert np.isnan(panel["600000.SH"]).all(), "无归属的股票应为 NaN"

    # 行业表缺失 → 报错必须给可复制命令
    import data.store.paths as data_paths
    original = data_paths.SW_INDUSTRY_MEMBER
    data_paths.SW_INDUSTRY_MEMBER = os.path.join(tempfile.gettempdir(), "not_exists_sw.parquet")
    try:
        _expect_exit(lambda: ctx_mod.industry_code_panel(days, ["000001.SZ"]),
                     "python scripts/fetch.py sw-industry", "行业表缺失")
    finally:
        data_paths.SW_INDUSTRY_MEMBER = original


def main() -> int:
    rng = np.random.default_rng(20261029)
    n_day, n_per = 30, 36
    cols = [f"S{i:03d}" for i in range(n_per)]
    df = pd.DataFrame(rng.normal(0, 1, (n_day, n_per)), columns=cols,
                      index=[f"202601{d:02d}" for d in range(1, n_day + 1)])

    # 1) 去极值：注入一个 100 倍极端值，应被 clip 到 k·MAD 之内
    shock = df.copy()
    shock.iloc[0, 0] = 100.0
    clipped = winsorize_rows(shock, k=3.0)
    assert clipped.iloc[0, 0] < 100.0, "winsorize 未截断极端值"
    med = np.nanmedian(shock.iloc[0].to_numpy(dtype=float))
    mad = np.nanmedian(np.abs(shock.iloc[0].to_numpy(dtype=float) - med))
    assert abs(clipped.iloc[0, 0] - (med + 3.0 * MAD_TO_SIGMA * mad)) < 1e-4, "截断位置不对"

    # 2) 市值中性：y = 0.7x + 噪声，残差应与 x 近似正交
    x = rng.normal(10, 1, (n_day, n_per))
    y = 0.7 * x + rng.normal(0, 0.3, (n_day, n_per))
    y_df = pd.DataFrame(y, columns=cols, index=df.index)
    x_df = pd.DataFrame(x, columns=cols, index=df.index)
    resid = size_neutral_rows(y_df, x_df, min_n=10)
    corr = np.corrcoef(resid.to_numpy().ravel(), x.ravel())[0, 1]
    assert abs(corr) < 1e-2, f"市值残差与 lnmv 仍相关（corr={corr:.4f}）"

    # 3) 行业中性：三组（A 组 12 只、B 组 12 只、C 组 3 只），C 组不足 min_group=5 应保持原值
    ind = pd.DataFrame(np.nan, index=df.index, columns=cols)
    ind.loc[:, cols[0:12]] = 1.0
    ind.loc[:, cols[12:24]] = 2.0
    ind.loc[:, cols[24:27]] = 3.0          # 只有 3 只 → 低于 min_group
    # cols[27:] 无行业归属
    level = pd.DataFrame(rng.normal(0, 1, (n_day, n_per)), columns=cols, index=df.index)
    level.loc[:, cols[0:12]] += 5.0        # A 组整体抬升 5：中性后应被抹掉
    level.loc[:, cols[12:24]] -= 3.0
    stats = {}
    neutral = industry_neutral_rows(level, ind, min_group=5, stats=stats, who="t")
    for group_cols in (cols[0:12], cols[12:24]):
        means = neutral.loc[:, group_cols].mean(axis=1)
        assert float(means.abs().max()) < 1e-4, f"组内残差均值非 0：{means.abs().max():.6f}"
    assert np.allclose(neutral.loc[:, cols[24:27]].to_numpy(), level.loc[:, cols[24:27]].to_numpy()), \
        "组内不足 min_group 的组被改了（应保持原值）"
    assert np.allclose(neutral.loc[:, cols[27:]].to_numpy(), level.loc[:, cols[27:]].to_numpy()), \
        "无行业归属的列被改了（应保持原值）"
    assert stats.get("industry_participated", 0) > 0 and stats.get("industry_skipped", 0) > 0, \
        f"计数缺失：{stats}"
    assert stats.get("industry_missing", 0) == n_day * (n_per - 27), f"missing 计数不对：{stats}"

    # 4) as-of 展开（半开区间）+ 行业表缺失的报错文案
    _asof_case()

    # 5) NaN 不被填充；全 NaN 行原样返回（行业 + 市值两维同时开）
    table_both = {"t": {
        "winsorize": {"enabled": True, "k": 3.0},
        "size_neutralize": {"enabled": True, "min_n": 3},
        "industry_neutralize": {"enabled": True, "min_group": 5},
    }}
    holey = df.copy()
    holey.iloc[:, :5] = np.nan
    holey.iloc[5, :] = np.nan
    out = apply(holey, table_both, {"lnmv": x_df, "ind": ind}, fid="t")
    assert int(out.iloc[:, :5].notna().to_numpy().sum()) == 0, "缺失被意外填充"
    assert int(out.iloc[5].notna().sum()) == 0, "全空行被意外填充"

    # 6) 三步全关时零改动（返回入参本身）
    table_off = {"t": {
        "winsorize": {"enabled": False, "k": 3.0},
        "size_neutralize": {"enabled": False, "min_n": 20},
        "industry_neutralize": {"enabled": False, "min_group": 5},
    }}
    assert apply(df, table_off, {}, fid="t") is df, "三步全关应原样返回"

    # 7) 逐因子真身：覆盖全部选股声明；中性开关与去极值口径由 `config/factor_library` 逐因子声明
    only = resolve_table()
    assert len(only) >= 300, f"逐因子表只有 {len(only)} 条，覆盖不全"
    for fid, block in list(only.items())[:20]:
        assert set(block) == {"winsorize", "size_neutralize", "industry_neutralize"}, fid
        assert block["winsorize"]["enabled"] is True, fid
    assert needs_industry(only) == any(b["industry_neutralize"]["enabled"] for b in only.values())
    assert needs_size(only) == any(b["size_neutralize"]["enabled"] for b in only.values())
    assert set(summary(only)) == {"per_factor"}, "summary 必须是整表快照"
    assert apply(df, only, {}, fid="alpha001") is not df, "去极值应实际执行（返回新对象）"

    # 8) 契约：未登记的 fid / 块键集缺多 / 非法取值都必须当场报错
    _expect_exit(lambda: config_of(only, "no_such_factor"),
                 "没有预处理口径", "未登记的因子")
    bad_lack = {"t": {"winsorize": {"enabled": True, "k": 3.0}}}
    _expect_exit(lambda: resolve_table(bad_lack), "键集必须恰好", "缺两个中性块")
    bad_extra = {"t": {**table_off["t"], "foo": {}}}
    _expect_exit(lambda: resolve_table(bad_extra), "键集必须恰好", "多一个未知块")

    # 9) 实验级中性覆盖：只翻开关布尔，null 不覆盖，不写时零拷贝
    assert merge_override(only, None) is only, "无覆盖时应原样返回入参（零拷贝）"
    assert merge_override(only, {}) is only, "空覆盖等价于不覆盖"
    ov = normalize_override({"industry": True, "size": None}, where="<test>")
    assert ov == {"industry": True}, f"null 应被丢掉：{ov}"
    merged = merge_override(only, {"industry": True}, where="<test>")
    fid0 = "small_cap_total_mv"
    original_industry = dict(only[fid0]["industry_neutralize"])
    assert merged[fid0]["industry_neutralize"]["enabled"] is True, \
        f"industry 覆盖后应开启且 min_group 保持库值：{merged[fid0]}"
    assert merged[fid0]["industry_neutralize"]["min_group"] == original_industry["min_group"], \
        "min_group 必须保持库值"
    assert merged[fid0]["size_neutralize"] == only[fid0]["size_neutralize"], "size 不该被顺带改"
    assert merged[fid0]["winsorize"] == only[fid0]["winsorize"], "winsorize 不该被顺带改"
    assert only[fid0]["industry_neutralize"] == original_industry, "覆盖不得写回入参（应返新表）"
    assert needs_industry(merged) is True, "覆盖 industry 后 needs_industry 应为 True"
    assert needs_size(merged) == needs_size(only), "只覆盖 industry 时 needs_size 不应变"

    # 9b) 不变量：规模类因子豁免市值中性（对自身回归 → 残差≈0，等同于把因子抹掉）
    from equity_selection.multifactor.s2_preprocess.preprocess_core import size_exempt
    assert size_exempt(fid0) and not size_exempt("rd_to_mv"), "size_exempt 判定错"
    merged_size = merge_override(only, {"size": True}, where="<test>")
    assert merged_size[fid0]["size_neutralize"]["enabled"] is False, "规模类因子必须豁免市值中性"
    assert merged_size["rd_to_mv"]["size_neutralize"]["enabled"] is True, "其余因子应开启"
    assert merged_size[fid0]["size_neutralize"]["min_n"] == only[fid0]["size_neutralize"]["min_n"], \
        "豁免只翻开关，min_n 应保持库值"
    both = merge_override(only, {"industry": True, "size": True}, where="<test>")
    assert both[fid0]["industry_neutralize"]["enabled"] is True, "行业中性对规模类照常生效"
    assert both[fid0]["size_neutralize"]["enabled"] is False, "行业+市值叠加时规模类仍豁免"
    assert needs_size(both) and needs_industry(both), "其余因子仍应触发两份数据读取"
    _expect_exit(lambda: normalize_override({"industry": True, "foo": 1}, where="<test>"),
                 "非法键", "覆盖多键")
    _expect_exit(lambda: normalize_override({"industry": "yes"}, where="<test>"),
                 "必须是布尔", "覆盖非布尔")
    _expect_exit(lambda: normalize_override([True], where="<test>"),
                 "必须是映射", "覆盖写成列表")

    # 10) 截断不变性（前视反证）：只喂到 t 日重算，t 日值必须与全量口径**逐位相同**
    #     —— 去极值/行业中性/市值中性都是当日截面算子，任何跨期借样本都会让这里出现差异。
    # 行业码是**数值**（与 `industry_code_panel` 的 as-of 展开一致），5 组均分、每组 ≥ min_group
    groups = [float(i % 5 + 1) for i in range(n_per)]
    ind_tr = pd.DataFrame([groups] * n_day, index=df.index, columns=cols, dtype="float64")
    table_ind = {"t": {"winsorize": {"enabled": True, "k": 3.0},
                       "size_neutralize": {"enabled": False, "min_n": 20},
                       "industry_neutralize": {"enabled": True, "min_group": 5}}}
    full_ind = apply(df, table_ind, {"ind": ind_tr}, fid="t")
    for cut in (9, 19, 27):
        t_day = df.index[cut]
        trunc = apply(df.loc[:t_day], table_ind, {"ind": ind_tr.loc[:t_day]}, fid="t")
        assert np.allclose(full_ind.loc[t_day].to_numpy(), trunc.loc[t_day].to_numpy(),
                           equal_nan=True, rtol=0.0, atol=0.0), \
            f"预处理有跨期信息（截断到 {t_day} 后重算不一致）"

    print("[preprocess] self-test 全部通过："
          "MAD 截断 / 市值残差正交 / 行业组内残差为零 / 半开区间 as-of / "
          "缺失不填充 / 全关零改动 / 逐因子真身 / 键集契约 / 实验级中性覆盖 / "
          "规模类豁免市值中性 / 截断不变性")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
