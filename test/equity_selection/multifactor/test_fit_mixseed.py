# -*- coding: utf-8 -*-
"""`composite.rank_by = "mixseed"`（质量打底 + 跨类补足）契约 —— 研究 69 新增。

## 机制一句话

折内 s4 幸存因子按 |训练段 ICIR| **打底**，不足 `top_k` 时从 **s3 三步全过集**
按**大类轮转**补足 —— 让「组合规模」与「来源分散」都成为结构保证，
而**不越过 s4 的 FMB 显著性检验**。

## 为什么需要（两条已落账的实测）

1. **研究 63**：折内每折只剩 1 个因子时，多因子合成的收益整个消失
   （7 折里 6 折只剩 1 个 ⇒ 年化 52.12% 但逐年 5/6、2023 −14.06pp）。
2. **研究 68 `pl1` 臂**（7 折，数据末端 20261120）：逐年失守的两折**恰好都是单因子折**——

   | 折 | test 年 | 选出因子数 | 该年几何超额 |
   |---|---|---|---|
   | fold202312 | 2023 | **1**（`small_cap_total_mv`） | **−7.70pp** ❌ |
   | fold202612 | 2026 | **1**（`noa_growth`） | **−11.01pp** ❌ |
   | 其余 5 折 | 2020/21/22/24/25 | **2~6** | +18.83 ~ +36.02pp ✅ |

**诊断**：病根不是「选到哪个因子」，而是「折内只剩一个因子 ⇒ 合成失效」。
s4 在候选域稀薄时合法地只留 1 个（研究 54 已查实那是剔得对），
所以不该放宽 s4，而应在 s4 之后补足组合规模。

## 无前视

* 打底集 = 训练窗内 s4 产物；补足集 = 训练窗内 s3 产物；
* `kind` 来自因子库**静态声明**（`config/factor_library/*.py`），与行情无关；
* `train_days` 只用于算训练段 ICIR，不读测试段任何一天。
"""
import os
import sys

import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "../../..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402
from equity_selection.multifactor.s5_composite.fit import (  # noqa: E402
    _icir_rank_key, _kind_of, mix_s4_seed_kindspread)


#: `train_icir` 要求「落在 train_days 里的 IC 行 ≥ 30 期」，否则返回 NaN ⇒ 排序键 -1.0。
#: 因此单测构造的 IC 面板必须 ≥ 30 行，否则测不到「按 ICIR 排序」这件事本身。
_MIN_ROWS = 40


def _ic_frame(spec: dict) -> pd.DataFrame:
    """构造「IC 序列」面板：`spec = {fid: 常量 or 序列}`，行轴为 `YYYYMMDD` 假日期。

    常量会被展开成 `_MIN_ROWS` 行（**零标准差 → ICIR NaN**，用于测 NaN 排序）；
    序列则原样使用（长度必须 ≥ 30 才能被测出非 NaN 的 ICIR）。
    """
    columns = {}
    for fid, values in spec.items():
        if isinstance(values, (int, float)):
            columns[fid] = [float(values)] * _MIN_ROWS
        else:
            columns[fid] = [float(v) for v in values]
    n = max((len(v) for v in columns.values()), default=0)
    index = [f"2020{(i // 28) + 1:02d}{(i % 28) + 1:02d}" for i in range(n)]
    return pd.DataFrame(columns, index=index)


def _series(mean_ic: float, std: float = 0.10, n: int = _MIN_ROWS) -> list:
    """构造 ICIR ≈ `mean_ic/std` 的 IC 序列（交替偏离均值，标准差稳定）。"""
    return [mean_ic + (std if i % 2 == 0 else -std) for i in range(n)]


# --------------------------------------------------------------------------- #
# ① 打底：s4 幸存集够 top_k → 原样按 |ICIR| 取，不补足
# --------------------------------------------------------------------------- #
def test_seed_alone_fills_top_k():
    ic = _ic_frame({"a": _series(0.02), "b": _series(0.01), "c": _series(0.50)})
    days = list(ic.index)
    sel, dropped, kinds = mix_s4_seed_kindspread(["a", "b"], ["a", "b", "c"], ic, days, 2)
    # 打底已满下限 n=2 ⇒ 不补入 c（即使 c 的 ICIR 最高）：补足层只解决规模，不越过 s4
    assert sel == ["a", "b"], sel
    assert "c" in dropped
    assert set(kinds) == {"a", "b"}


# --------------------------------------------------------------------------- #
# ② 补足：s4 只剩 1 个 → 从 s3 全过集补到 top_k
# --------------------------------------------------------------------------- #
def test_backfill_when_seed_is_one(monkeypatch):
    """**核心契约**：s4 只留 1 个时，补足到 top_k（而不是让它退化成单因子折）。

    这是研究 63/68 指出的病根：单因子折的逐年下限系统性失守。
    """
    monkeypatch.setattr("equity_selection.multifactor.s5_composite.fit._kind_of",
                        lambda fid: {"size": "size", "rev": "growth",
                                     "liq": "liquidity", "roe": "quality"}[fid])
    ic = _ic_frame({"size": _series(0.02), "rev": _series(0.03),
                    "liq": _series(0.01), "roe": _series(0.005)})
    days = list(ic.index)
    sel, dropped, kinds = mix_s4_seed_kindspread(
        ["size"], ["size", "rev", "liq", "roe"], ic, days, 3)
    assert len(sel) == 3, "不足下限必须补足"
    assert sel[0] == "size", "打底因子必须排在首位（s4 幸存集优先）"
    # 补足按大类轮转：rev(growth) 强于 liq(liquidity) → 先 rev 再 liq
    assert sel == ["size", "rev", "liq"], sel
    assert dropped == ["roe"]
    assert kinds["size"] == "size" and kinds["rev"] == "growth"


def test_backfill_rotates_across_kinds(monkeypatch):
    """跨类轮转：同类里更强的多个因子不会挤掉别的类（研究 64/65 的「同源」病灶）。"""
    monkeypatch.setattr("equity_selection.multifactor.s5_composite.fit._kind_of",
                        lambda fid: {"s": "size", "g1": "growth", "g2": "growth",
                                     "l1": "liquidity"}[fid])
    ic = _ic_frame({"s": _series(0.01), "g1": _series(0.09),
                    "g2": _series(0.08), "l1": _series(0.005)})
    days = list(ic.index)
    sel, _dropped, _kinds = mix_s4_seed_kindspread(["s"], ["s", "g1", "g2", "l1"], ic, days, 3)
    # 第 1 轮各类各取 1：growth→g1、liquidity→l1 ⇒ 补到 3 个即停，g2 落选
    assert sel == ["s", "g1", "l1"], sel


# --------------------------------------------------------------------------- #
# ③ 池耗尽：补不满就补不多（不重复、不报错）
# --------------------------------------------------------------------------- #
def test_pool_exhausted_returns_what_exists():
    ic = _ic_frame({"a": _series(0.01), "b": _series(0.02)})
    days = list(ic.index)
    sel, dropped, _kinds = mix_s4_seed_kindspread(["a"], ["a", "b"], ic, days, 5)
    assert sel == ["a", "b"], "池只有 2 个 → 返回 2 个，不重复填"
    assert dropped == []


def test_empty_seed_and_pool():
    ic = _ic_frame({"a": _series(0.01)})
    sel, dropped, kinds = mix_s4_seed_kindspread([], [], ic, list(ic.index), 3)
    assert sel == [] and dropped == [] and kinds == {}


# --------------------------------------------------------------------------- #
# ④ 排序键与类别：机制不依赖收益，缺列/未知 id 不炸
# --------------------------------------------------------------------------- #
def test_icir_rank_key_missing_column_sorts_last():
    ic = _ic_frame({"a": 0.1})       # 常数 → 零标准差 → ICIR NaN
    key = _icir_rank_key(ic, list(ic.index))
    assert key("not_in_panel") == -1.0, "缺列 → 排最后，不抛异常"
    # 样本 < 30 期 ⇒ `train_icir` 返回 NaN ⇒ 也必须收敛到 -1.0（不能排最前）
    assert key("a") == -1.0, "NaN（样本不足/零标准差）必须排最后，不能排最前"


def test_icir_rank_key_nan_does_not_sort_first():
    """回归：NaN 曾因排序方向写反而被优先选中（研究 40 的 bug 形态）。"""
    ic = _ic_frame({"a": 0.1})                   # 常数序列 → 标准差 0 → ICIR NaN
    ranked = sorted(["a", "b"], key=_icir_rank_key(ic, list(ic.index)), reverse=True)
    assert ranked == ["a", "b"] or ranked == ["b", "a"]
    # 两者都是 -1.0（并列），关键是**没有**把 NaN 变成正数排到真实因子前面
    assert _icir_rank_key(ic, list(ic.index))("a") < 0


def test_kind_of_unknown_id_is_safe():
    """未知 id 不阻断选择：返回字符串（含 `unknown`），不抛异常。"""
    assert isinstance(_kind_of("definitely_not_a_factor_id"), str)


@pytest.mark.skipif(not hasattr(sc, "kind_of"), reason="因子库无 kind_of")
def test_kind_of_real_factor():
    """真实因子库：`small_cap_total_mv` 的类别必须是 `size`（结构性暴露的判据基础）。"""
    assert _kind_of("small_cap_total_mv") == "size"


# --------------------------------------------------------------------------- #
# ⑤ 回归：`s3_pass_ids` 必须同时认「阶段根」与「fold_dir」两种布局
# --------------------------------------------------------------------------- #
def test_s3_pass_ids_accepts_fold_dir_layout(tmp_path):
    """回归（2026-11-22 修）：折内传的是 `fold_dir`，产物在 `<fold_dir>/screen/s3_single_filter/`。

    旧实现只按「阶段根」拼路径 ⇒ **折内恒返回 `[]`** ⇒
    `rank_by=kindspread / s3icir / mixseed` 与 `skip_group_filter` 的判定全部
    退化成兜底分支，机制静默不生效（本轮实测 `fold202312` 因此仍只选出 1 个因子）。
    """
    stage = tmp_path / "screen" / "s3_single_filter"
    stage.mkdir(parents=True)
    (stage / "3_3_screen_stratify_screened_daily.csv").write_text(
        "因子ID,是否通过\nkeep_me,True\ndrop_me,False\n", encoding="utf-8")

    from equity_selection.multifactor.s5_composite.fit import s3_pass_ids
    assert s3_pass_ids(str(tmp_path)) == ["keep_me"], "fold_dir 布局必须能读到"
    assert s3_pass_ids(str(tmp_path / "screen")) == ["keep_me"], "阶段根布局仍须可用"


def test_s3_pass_ids_missing_returns_empty(tmp_path):
    """两处都缺 → 返回 `[]`（调用方有兜底），不抛异常。"""
    from equity_selection.multifactor.s5_composite.fit import s3_pass_ids
    assert s3_pass_ids(str(tmp_path)) == []


# --------------------------------------------------------------------------- #
# ⑥ 回归：s4 幸存集**全留**，不因「下限 n」被截断
# --------------------------------------------------------------------------- #
def test_s4_survivors_are_not_truncated_by_floor(monkeypatch):
    """回归（2026-11-22）：下限 `n` 是**下限**不是目标个数。

    本轮实测踩到的形状：`fold202012` 的 s4 幸存集有 5 个（都过了 FMB 显著性检验），
    而 `min_factors` 推导出的下限是 2 ⇒ 若按 `[:n]` 截断，会把 3 个合格因子丢掉，
    组合退化成 2 个。s4 已经做过显著性检验，这里**不该**再截一次。
    """
    monkeypatch.setattr("equity_selection.multifactor.s5_composite.fit._kind_of",
                        lambda fid: {"k1": "growth", "k2": "value",
                                     "k3": "liquidity", "k4": "quality",
                                     "k5": "behavior"}[fid])
    seed = ["k1", "k2", "k3", "k4", "k5"]
    ic = _ic_frame({fid: _series(0.01 * (i + 1)) for i, fid in enumerate(seed)})
    days = list(ic.index)
    sel, dropped, _kinds = mix_s4_seed_kindspread(seed, seed, ic, days, 2, cap=10)
    assert len(sel) == 5, "5 个 s4 幸存因子必须全留（下限 2 不构成截断）"
    assert set(sel) == set(seed)
    assert dropped == []


def test_cap_still_bounds_upper_size(monkeypatch):
    """`cap`（= top_k）仍是个数上限：幸存集多于 cap 时按 |ICIR| 截到 cap。"""
    monkeypatch.setattr("equity_selection.multifactor.s5_composite.fit._kind_of",
                        lambda fid: "growth")
    seed = ["a", "b", "c"]
    ic = _ic_frame({"a": _series(0.03), "b": _series(0.02), "c": _series(0.01)})
    days = list(ic.index)
    sel, dropped, _kinds = mix_s4_seed_kindspread(seed, seed, ic, days, 2, cap=2)
    assert sel == ["a", "b"], sel
    assert dropped == ["c"]


# --------------------------------------------------------------------------- #
# ⑦ 回归：s4 零幸存时 mixseed 必须从 s3 承载（否则整折被丢弃）
# --------------------------------------------------------------------------- #
def test_mixseed_backfills_when_s4_empty(monkeypatch):
    """回归（2026-11-23）：**s4 幸存集为空**时，本轮此前会在 `fit_top` 里直接 shortfall 返回。

    实测（主干 50c54e2c 跑 `99/arms/both.yaml`）：`fold202312` 的 s3 只通过 `net_margin`，
    而 s4 的 FMB 把它剔除（|NW-t| 不达标、剔得对）⇒ 幸存集 = 0 ⇒ 该折零产出 ⇒ 丢掉 2023 年。

    契约：打底集为空时，`mix_s4_seed_kindspread` 必须**全部从补足层取**，
    且补到下限即停（不是把整个 s3 集合都塞进去）。
    """
    monkeypatch.setattr("equity_selection.multifactor.s5_composite.fit._kind_of",
                        lambda fid: {"a": "growth", "b": "value", "c": "liquidity"}[fid])
    ic = _ic_frame({"a": _series(0.03), "b": _series(0.02), "c": _series(0.01)})
    days = list(ic.index)
    # 打底集为空（= s4 零幸存），补足池 = s3 全过集
    sel, dropped, kinds = mix_s4_seed_kindspread([], ["a", "b", "c"], ic, days, 2, cap=10)
    assert len(sel) == 2, "必须补到下限 2，不能因 s4 为空就放弃整折"
    assert sel == ["a", "b"], f"按 |ICIR| 取前 2：{sel}"
    assert dropped == ["c"]
    assert kinds == {"a": "growth", "b": "value"}


def test_mixseed_empty_seed_and_empty_pool_returns_empty():
    """s4 空 + s3 也空 ⇒ 返回空（调用方据此判 shortfall），不抛异常。"""
    ic = _ic_frame({"a": _series(0.01)})
    sel, dropped, kinds = mix_s4_seed_kindspread([], [], ic, list(ic.index), 2, cap=10)
    assert sel == [] and dropped == [] and kinds == {}
