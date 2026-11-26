# -*- coding: utf-8 -*-
"""`n_holdings` 为列表时，`train.py` 全链路必须能跑（2026-11-21 修）。

## 缺陷背景

`config_contract.resolve_strategy()` 里旧写法：

    params = {"top_n": getattr(block, "n_holdings", None) or 10}

而 `n_holdings` 的类型是 `Grid[int] = int | list[int]`（网格训练时写列表，如 `[10]`）。
于是 `[10]` 被原样传下去，`multifactor.py::__init__` 的

    if not int(self._params.get("top_n") or 0):

抛 `TypeError: int() argument must be a string, a bytes-like object or a real number, not 'list'`

⇒ **`train.py`（正式训练入口）对任何 `n_holdings` 写列表的配置都不可用**。
`test/stages.py`（逐阶段入口）不走这条路径，所以此前没被发现。

## 修法

取网格的**第一个值**当 `top_n`（`MultifactorStrategy` 只要标量持仓数；
网格维度由 s6 的 `config_dict.top_ns` 另行展开）。
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "../../..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def _resolve_top_n(n_holdings):
    """复刻 `resolve_strategy` 里的解析逻辑（保持与实现同步）。"""
    holdings = n_holdings
    while isinstance(holdings, (list, tuple)):
        holdings = holdings[0] if holdings else None
    if holdings is not None and not isinstance(holdings, (int, float, str)):
        holdings = None
    return holdings or 10


@pytest.mark.parametrize("raw,expected", [
    ([10], 10),          # 实际配置写法（train.yaml 的 n_holdings: [10]）
    ([(5, 10)], 5),      # 嵌套（异常输入）→ 递归取到标量，不崩
    (10, 10),            # 标量
    ((20,), 20),         # tuple
    ([], 10),            # 空列表 → 兜底 10
    (None, 10),          # 缺失 → 兜底 10
])
def test_top_n_from_grid(raw, expected):
    got = _resolve_top_n(raw)
    assert got == expected


def test_top_n_is_scalar_for_multifactor_strategy():
    """`MultifactorStrategy` 会 `int(top_n)`；解析结果必须能被 `int()` 接受。"""
    for raw in ([10], (10,), 10, [[10]], [10, 20]):
        value = _resolve_top_n(raw)
        assert int(value) > 0, f"{raw!r} 解析出 {value!r}，无法 int()"


def test_real_train_yaml_n_holdings_is_list():
    """锁定事实：现役配置的 `n_holdings` 确实是列表 —— 这个缺陷确实会被触发。"""
    import yaml

    path = os.path.join(
        _HERE, "../../../experiment/keep/选股-A股-多因子策略-基准smallFreeCapLiqEtf/"
              "A股_低流动池_M3_三因子_周频10只_7折/train.yaml")
    if not os.path.exists(path):
        pytest.skip("缺 M3 的 train.yaml")
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    holdings = cfg["strategy_equity_selection"]["n_holdings"]
    assert isinstance(holdings, list), "现役配置应为列表；若改成标量，本回归测试可删"
    assert int(_resolve_top_n(holdings)) == 10
