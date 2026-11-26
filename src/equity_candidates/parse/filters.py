# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/parse/filters.py

parse.filters：`stock_candidates.filters` 的**唯一解析与归一实现**（零 IO）。

## 职责

  · 字段字典 `FILTER_FIELDS`（4 个字段 + 落盘单位 + 所需宽表）与算符 `FILTER_OPS`；
  · 市场本币的单位表 `units_of` / `market_units`（cn 元 / us 美元 / hk 港元）；
  · `normalize_filters`：把 YAML 原值（带 `unit`）换算成**落盘单位**并校验形状（幂等）；
  · `filter_text` / `filter_report`：条件的人话（日志/报告/报错共用）。

本模块不读盘、不认识策略；`equity_candidates/resolve.py` 只负责把归一后的条件**施加**到逐日面板上。
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from data.contract.board import market_key  # noqa: E402  市场名归一（板块口径真身）

#: 市场本币的四个量级词（阈值单位只在这里声明一次；顺序 base < thousand < ten_thousand < hundred_million）
MARKET_CURRENCY: Dict[str, Dict[str, str]] = {
    "cn": {"base": "元", "thousand": "千元", "ten_thousand": "万元", "hundred_million": "亿元"},
    "us": {"base": "美元", "thousand": "千美元", "ten_thousand": "万美元", "hundred_million": "亿美元"},
    "hk": {"base": "港元", "thousand": "千港元", "ten_thousand": "万港元", "hundred_million": "亿港元"},
}

UNIT_SCALE: Dict[str, float] = {
    "base": 1.0, "thousand": 1e3, "ten_thousand": 1e4, "hundred_million": 1e8,
}

FILTER_FIELDS: Dict[str, Dict] = {
    "circ_mv": {
        "table": "mv_circ_mv", "native": "万元", "native_level": "ten_thousand",
        "levels": ("base", "ten_thousand", "hundred_million"),
        "desc": "流通市值", "window": False,
    },
    "total_mv": {
        "table": "mv_total_mv", "native": "万元", "native_level": "ten_thousand",
        "levels": ("base", "ten_thousand", "hundred_million"),
        "desc": "总市值", "window": False,
    },
    "avg_amount": {
        "table": "raw_amount", "native": "千元", "native_level": "thousand",
        "levels": ("base", "thousand", "ten_thousand", "hundred_million"),
        "desc": "日均成交额", "window": True,
    },
    "turnover_rate": {
        "table": "mv_turnover_rate", "native": "%", "native_level": "",
        "levels": (),
        "desc": "换手率", "window": False,
    },
}


def units_of(market: str, field: str) -> Dict[str, float]:
    """该市场该指标的 `{单位词: 换算到落盘单位的因子}`（配置里能写哪些单位由它决定）。

    例：`units_of("cn", "circ_mv")` → `{"元": 1e-4, "万元": 1.0, "亿元": 1e4}`；
        `units_of("us", "circ_mv")` → `{"美元": 1e-4, "万美元": 1.0, "亿美元": 1e4}`。
    比率类指标（`turnover_rate`）不参与币种，恒为 `{"%": 1.0}`。
    """
    if field not in FILTER_FIELDS:
        raise SystemExit(f"[pools] 未知门槛字段 {field!r}（可选 {sorted(FILTER_FIELDS)}）")
    meta = FILTER_FIELDS[field]
    if not meta["levels"]:
        return {meta["native"]: 1.0}
    mkt = market_key(market)
    words = MARKET_CURRENCY[mkt]
    base = UNIT_SCALE[meta["native_level"]]
    return {words[lv]: UNIT_SCALE[lv] / base for lv in meta["levels"]}


def market_units(market: str) -> Dict[str, Dict[str, float]]:
    """该市场全部门槛指标的单位表（报错文案 / 文档同步用）。"""
    return {field_name: units_of(market, field_name) for field_name in FILTER_FIELDS}

#: 支持的比较符（条件之间恒为 AND；要「区间」写两条）
FILTER_OPS: Tuple[str, ...] = ("<", "<=", ">", ">=")

#: 单条条件允许的键（多余键报错，防拼写错误被静默忽略）
FILTER_KEYS: Tuple[str, ...] = ("field", "op", "value", "unit", "window")


def normalize_filters(filters: Any, market: str = "cn", where: str = "") -> Optional[Dict]:
    """`stock_candidates.filters` → **规范化表达式树**（幂等；`None` = 不设条件）。

    ## 语法（受控 JSON-logic，2026-11-11 用户决议）

    叶子条件：`{field, op, value, unit, window?}`（`value` 换算到该字段的落盘单位）；
    逻辑节点：`{all: [节点, ...]}` / `{any: [节点, ...]}` / `{not: 节点}`，可任意嵌套。
    **扁平列表等价于 `{"all": [...]}`**（旧配置零改动）。

    ## 为什么是受控语法而不是自由表达式

    可静态校验（形状、字段、单位、窗口）、可生成人话（`filter_report`）、可对冻结快照
    保持兼容（`predict/*/strategy.json` 里的扁平列表解析成 `all`）；自由 DSL 会引入
    解析器与注入风险，收益不成比例。

    `market` 决定可用币种词（cn 元 / us 美元 / hk 港元）；写错币种当场报错。

    **本函数只做「形状 + 单位」归一，不判数据可得性**：cn 走逐日宽表，us/hk 走单行清单快照
    （只有总市值 `total_mv` 一列），字段能不能用由建池侧 `equity_candidates/resolve.py::_snapshot_leaf`
    按市场判并快速失败（报错文案含「不可用」+ 补数方向）。在这里一刀切「非 cn 全部拒绝」
    会把「us 用 total_mv 写条件」这条合法路径也堵掉（2026-11-12 修正）。
    """
    if filters is None or filters == "" or filters == () or filters == [] or filters == {}:
        return None
    mkt = market_key(market) if market not in (None, "") else "cn"
    return _norm_node(filters, mkt, where or "该配置")


def _norm_node(node: Any, mkt: str, where: str, path: str = "filters") -> Any:
    """递归归一一个节点（叶子 / all / any / not）。"""
    if isinstance(node, (list, tuple)):
        if not node:
            raise SystemExit(f"[pools] {where} 的 {path} 是空列表：至少写一条条件，"
                             f"或整体写 filters: [] 表示不设条件")
        return {"all": [_norm_node(node_item, mkt, where, f"{path}[{i}]")
                        for i, node_item in enumerate(node, 1)]}
    if not isinstance(node, Mapping):
        raise SystemExit(f"[pools] {where} 的 {path} 必须是条件映射或 all/any/not 节点，"
                         f"得到 {type(node).__name__}")
    keys = {str(key_name) for key_name in node}
    logic = keys & {"all", "any", "not"}
    if logic:
        if len(keys) != 1:
            raise SystemExit(f"[pools] {where} 的 {path} 逻辑节点只能有一个键"
                             f"（all / any / not 之一），当前 {sorted(keys)}")
        op = logic.pop()
        node_value = node[op]
        if op == "not":
            if isinstance(node_value, (list, tuple)):
                raise SystemExit(f"[pools] {where} 的 {path}.not 只接受**单个**节点"
                                 f"（要否定多个条件请写 not: {{any: [...]}}）")
            return {"not": _norm_node(node_value, mkt, where, f"{path}.not")}
        if not isinstance(node_value, (list, tuple)) or not node_value:
            raise SystemExit(f"[pools] {where} 的 {path}.{op} 必须是非空列表")
        return {op: [_norm_node(node_item, mkt, where, f"{path}.{op}[{i}]")
                     for i, node_item in enumerate(node_value, 1)]}
    unknown = keys - set(FILTER_KEYS)
    if unknown:
        raise SystemExit(f"[pools] {where} 的 {path} 有未知键 {sorted(unknown)}"
                         f"（叶子可用 {list(FILTER_KEYS)}；逻辑节点用 all / any / not）")
    return _norm_leaf(node, mkt, f"{where} 的 {path}")


def flatten_all(node: Any) -> Optional[Tuple[Dict, ...]]:
    """纯 `all` 树 → 叶子元组；含 `any` / `not` → `None`（供「是否等于某条指数口径」比较）。

    **同时接受 YAML 的扁平列表**（`[{field, op, value, unit}, ...]`）：它等价于
    `{"all": [...]}`。这条兼容是必需的——`_apply_default_pool` 注入默认池时传的就是
    未归一的原始列表（见 `adapter._apply_default_pool`），少了这一条，
    整个 list 会被当成**一个叶子**，`filters_for_yaml` 里的 `dict(list)` 直接抛
    `ValueError: dictionary update sequence element #0 has length N`（2026-11-12 修）。
    """
    if node is None:
        return ()
    if isinstance(node, (list, tuple)):
        node = {"all": list(node)}
    if "all" in node:
        out: List[Dict] = []
        for child in node["all"]:
            sub = flatten_all(child)
            if sub is None:
                return None
            out.extend(sub)
        return tuple(out)
    if "any" in node or "not" in node:
        return None
    return (node,)


def filters_for_yaml(node: Any) -> Any:
    """规范化树 → **可写回 YAML / 冻结快照**的形式。

    纯 `all`（含旧的扁平列表语义）→ 叶子列表（保持历史快照的形状）；
    含 `any` / `not` → 原样返回整棵树（只有新代码能读懂，旧代码会当成未知形状）。
    """
    if node is None:
        return []
    flat = flatten_all(node)
    if flat is not None:
        return [dict(field_name) for field_name in flat]
    return node


def filters_flat(node: Any) -> Any:
    """树 → 叶子元组（仅纯 `all`）；含逻辑节点返回 `None`（用于「是否等于某条指数口径」）。"""
    return flatten_all(node)


def filter_report(filters: Any, market: str = "cn") -> List[str]:
    """条件树的人话摘要（日志/报告/报错用），返回**列表**（顶层 `all` 一项一条）。

    递归：`all` → `且`、`any` → `或`、`not` → `非`；括号只在该层有多个子节点时加。
    """
    if filters is None:
        return []
    node = filters
    if "all" in node:
        return [_node_text(node_item, market) for node_item in node["all"]]
    return [_node_text(node, market)]


def _node_text(node: Any, market: str) -> str:
    """单个节点的人话（含嵌套）。"""
    if "field" in node:
        return filter_text(node, market)
    if "all" in node:
        parts = [_node_text(node_item, market) for node_item in node["all"]]
        return parts[0] if len(parts) == 1 else "(" + " 且 ".join(parts) + ")"
    if "any" in node:
        parts = [_node_text(node_item, market) for node_item in node["any"]]
        return parts[0] if len(parts) == 1 else "(" + " 或 ".join(parts) + ")"
    if "not" in node:
        return "非 " + _node_text(node["not"], market)
    return str(node)


def _norm_leaf(raw: Any, mkt: str, tag: str) -> Dict:
    """单条条件 → 落盘单位的规范化叶子（幂等；`tag` 用于报错定位）。"""
    if True:
        if not isinstance(raw, Mapping):
            raise SystemExit(f"[pools] {tag} 必须是映射（{{field: .., op: .., value: ..}}），"
                             f"得到 {type(raw).__name__}")
        unknown = [key_name for key_name in raw if str(key_name) not in FILTER_KEYS]
        if unknown:
            raise SystemExit(f"[pools] {tag} 有未知键 {unknown}（可用 {list(FILTER_KEYS)}）")
        field = str(raw.get("field") or "").strip()
        if field not in FILTER_FIELDS:
            raise SystemExit(f"[pools] {tag} 的 field={field!r} 不支持"
                             f"（可选 {sorted(FILTER_FIELDS)}）")
        meta = FILTER_FIELDS[field]
        units = units_of(mkt, field)                    # 本市场本币的单位表
        op = str("<" if raw.get("op") is None else raw.get("op")).strip()
        if op not in FILTER_OPS:
            raise SystemExit(f"[pools] {tag} 的 op={op!r} 不支持"
                             f"（可选 {list(FILTER_OPS)}；条件之间恒为 AND）")
        if raw.get("value") is None:
            raise SystemExit(f"[pools] {tag} 缺少 value")
        try:
            node_value = float(raw["value"])
        except (TypeError, ValueError):
            raise SystemExit(f"[pools] {tag} 的 value={raw['value']!r} 不是数字") from None
        unit = raw.get("unit")
        if unit in (None, ""):
            if field == "turnover_rate":
                unit = meta["native"]
            else:
                raise SystemExit(
                    f"[pools] {tag} 缺少 unit：{field} 的落盘单位是 {meta['native']}，"
                    f"配置必须显式写单位（market={mkt} 可用 {sorted(units)}）——"
                    f"「50 亿」写成 50 会让候选池缩到几乎为空，这类量级错误必须当场拦下")
        unit = str(unit).strip()
        if unit not in units:
            raise SystemExit(
                f"[pools] {tag} 的 unit={unit!r} 不支持（market={mkt} 下 {field} 可用 "
                f"{sorted(units)}）：单位随市场本币走——cn 用元/万元/亿元，"
                f"美股用美元/万美元/亿美元，港股用港元/万港元/亿港元")
        native = node_value * float(units[unit])
        window = raw.get("window")
        if meta["window"]:
            if window in (None, "", 0):
                raise SystemExit(f"[pools] {tag} 缺少 window：{field} 是「N 日日均」口径，"
                                 f"必须写 window: 120（窗口长度影响结果，不能有隐含缺省）")
            try:
                win_n = int(window)
            except (TypeError, ValueError):
                raise SystemExit(f"[pools] {tag} 的 window={window!r} 不是整数") from None
            if win_n < 2:
                raise SystemExit(f"[pools] {tag} 的 window={win_n} 太小（至少 2 个交易日）")
        else:
            if window not in (None, "", 0):
                raise SystemExit(f"[pools] {tag} 的 {field} 不需要 window（只有 avg_amount "
                                 f"这类「N 日均」口径才写）")
            win_n = 0
        # 归一后的 unit 记**该市场的币种词**（cn 仍是「万元」，us 是「万美元」）：
        # 这样对结果再归一一次仍然恒等（idempotent），也让报告/日志显示本币单位。
        native_unit = (meta["native"] if not meta["levels"]
                       else _currency_word(mkt, meta["native_level"]))
        return {"field": field, "op": op, "value": native, "unit": native_unit,
                "window": win_n}




def _currency_word(market: str, level: str) -> str:
    """该市场在某个量级上的币种词（`("cn", "hundred_million")` → `亿元`）。"""
    mkt = market_key(market) if market not in (None, "") else "cn"
    return MARKET_CURRENCY[mkt][level]


def filter_text(field_name: Dict, market: str = "cn") -> str:
    """单条条件的人话（日志/报告用）：`流通市值 < 25亿元` / `近60日日均成交额 < 5000万元`。

    `market` 决定币种词（us → `25亿美元`、hk → `25亿港元`）；数值仍是落盘单位（万元/千元），
    只换展示词，不换数值口径。
    """
    meta = FILTER_FIELDS.get(str(field_name.get("field")), {})
    label = meta.get("desc") or str(field_name.get("field"))
    win = int(field_name.get("window") or 0)
    if win:
        label = f"近{win}日{label}"
    node_value = float(field_name.get("value") or 0.0)
    unit = str(field_name.get("unit") or "")
    # 归一后的 unit 是**本币词**（cn 万元 / us 万美元 / hk 万港元），量级相同：
    # 先反查量级，再只换展示词，避免出现「1e+07万美元」这种不可读的写法。
    level = next((lv for words in MARKET_CURRENCY.values()
                  for lv, w in words.items() if w == unit), "")
    if level == "ten_thousand":
        text_val, text_unit = ((f"{node_value / 1e4:g}", _currency_word(market, "hundred_million"))
                               if abs(node_value) >= 1e4 else
                               (f"{node_value:g}", _currency_word(market, "ten_thousand")))
    elif level == "thousand":
        text_val, text_unit = ((f"{node_value / 1e5:g}", _currency_word(market, "hundred_million"))
                               if abs(node_value) >= 1e5 else
                               (f"{node_value / 10:g}", _currency_word(market, "ten_thousand"))
                               if abs(node_value) >= 10 else
                               (f"{node_value:g}", _currency_word(market, "thousand")))
    else:
        text_val, text_unit = f"{node_value:g}", unit
    return f"{label} {field_name.get('op')} {text_val}{text_unit}"


# --------------------------------------------------------------------------- #
# 默认池「小市值低流动指数」的派生函数（`smallfreecapliq_filters` / `smallfreecapliq_pool_block` /
# `is_smallfreecapliq_pool`）与口径 `SMALLFREECAPLIQ_RULE` **2026-11-03 已迁到 `src/benchmark/`（现 `custom/rules.py`）**：
# 那是「指数定义」，不属数据层的池契约。本模块只在下面两处命名函数里**延迟 import** 它们。
# --------------------------------------------------------------------------- #



def _compare(vals: np.ndarray, op: str, thr: float) -> np.ndarray:
    """比较掩码（NaN 天然 False：`np.isfinite` 已在外层拦掉，这里只做算术比较）。"""
    if op == "<":
        return vals < thr
    if op == "<=":
        return vals <= thr
    if op == ">":
        return vals > thr
    return vals >= thr




