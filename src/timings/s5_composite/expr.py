# -*- coding: utf-8 -*-
"""timings.s5_composite.expr：**布尔信号表达式内核**（与/或/非，DNF 规范形式）。

**库模块**（无可执行入口）：被 `timings/s5_composite/levels.py`、`timings/s5_composite/rule_learn.py`
import，不在文档锚点扫描范围内（`scripts/smoke.py::_ANCHOR_SKIP`）。

## 为什么只有与/或/非，且为什么取 DNF

择时信号在本轮只做**布尔组合**（加法/加权合成仍走老路径 `CompositeTiming`，一行不改）。
与/或/非对布尔函数是**函数完备**的，而其中「或项之合取项」这一形式（DNF）：

```text
A(x) < 0.10  且  B(y) < 0.20        ← 一个合取项（term）
或者  C(z) < 0.05                    ← 另一个合取项
```

既能把任意嵌套的手写配置**规范化**成同一种结构，也能直接承载学习器的输出——
于是「求值 / 化简 / 包含判定 / 摘要 / 冻结回 YAML」只需要一套实现，不存在两套求值器。

## 结构

| 层 | 类型 | 说明 |
|---|---|---|
| 字面量 | `Literal(label, cmp, value, neg, basis)` | 一个因子实例在阈值上的判定；`neg` 表达「非」 |
| 合取项 | `frozenset[Literal]` | AND；**空 frozenset = 恒真**（无条件档用得到） |
| 表达式 | `DNF = tuple[frozenset[Literal], ...]` | OR；**空 tuple = 恒假**（永不触发） |

约定：`DNF` 一建立就过 `simplify()`（去矛盾项、去重复项、吸收律 `A OR (A AND B) = A`、
确定性排序），因此**相等即语义等价**，可直接当缓存键与冻结快照比较。

## 求值：Kleene 三值逻辑（缺数据不猜）

`NaN` 表示「该日不知道」：`cmp(NaN) = NaN`、`not(NaN) = NaN`、
`and` 有 False 取 False、否则有 NaN 取 NaN、否则 True；`or` 对偶。
理由与 `rules.apply_buckets` 一致：把「不知道」当成「不成立」会在预热期制造假信号。
最终 NaN 仓位由 `positions_from_series` 落到 `default_pos`（仓位层唯一兜底点）。

## 配置写法（`params.levels[i].of`）

```yaml
of:
  op: or
  of:
    - op: and
      of:
        - {op: cmp, cmp: lt, cut: 0.10, of: {op: factor, factor: drawdown, factor_params: {window: 250}}}
        - {op: cmp, cmp: lt, cut: 0.20, of: {op: factor, factor: macro_score, factor_params: {lookback: 60}}}
    - {op: not, of: {op: cmp, cmp: lt, cut: 0.05, of: {op: factor, factor: nav_dd, factor_params: {window: 120}}}}
```

约束（全部在构造期报错，不留到回测中途）：

* `and` / `or` 至少两个子节点；`not` 恰好一个子节点；
* `cmp.of` **必须是因子叶子**（`op: factor`）——没有 `linear`，连续的中间量不存在，
  所以「阈值化」永远是「因子 vs 阈值」；
* `basis` 本轮只接受 `pct`（滚动分位）；`value`（原始值口径）需要额外原值矩阵，
  尚未接入预研链路，写了直接报错并说明缺口（不静默降级）；
* 叶子参数必须与因子声明**恰好相等**（缺键/多键都报错）；
* 项内字面量数 ≤ `max_leaves`、项数 ≤ `max_terms`、不同字面量数 ≤ `max_literals`
  （真身 `config/timings/gates.yaml::s5_rule_learn`，超限直接报错——避免指数爆炸与"看起来穷尽了"）。

## 与老路径的关系

老路径 `score = combine_scores(加权分位) → sigmoid → buckets` 完全不动；
本模块只服务新信号 `signal: levels`。两者共用**同一处** `shift(1)`（见 `signals.positions_from_series`）。
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from timings import factors as _factors

#: 允许的比较符（词表属代码；`cmp` 的取值域）
CMP_OPS: tuple = ("lt", "le", "gt", "ge")

#: 比较符 → 展示符号
_SYM = {"lt": "<", "le": "≤", "gt": ">", "ge": "≥"}

#: 每个操作符允许的键（键集必须**恰好**相等）
_KEYS = {
    "factor": ("op", "factor", "factor_params", "basis"),
    "cmp": ("op", "cmp", "cut", "of"),
    "and": ("op", "of"),
    "or": ("op", "of"),
    "not": ("op", "of"),
}

#: 叶子口径（`pct` = 滚动分位 0~1；`value` = 因子原始值）
BASIS_OPS: tuple = ("pct", "value")

#: 本模块需要的护栏键（真身 = `config/timings/gates.yaml::s5_rule_learn`）
LIMIT_KEYS: tuple = ("max_leaves", "max_terms", "max_literals")

#: 比较运算符（numpy）
_CMP_FN = {
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
}


class Literal(NamedTuple):
    """一个阈值判定：`label <cmp> value`（`neg=True` 再取逻辑非）。

    `factor` / `params_key` 让字面量**自足**：求值（线上走 `ctx` 重算因子）与冻结
    （写回 `params.levels`）都不需要外部实例表。学习器从分位矩阵建字面量时由
    `instances` 补齐这两项；缺它们时求值/冻结会直接报错而不是静默算错。
    """

    label: str          # 因子实例 label（`factors.base.instance_label`）
    cmp: str            # CMP_OPS 之一
    value: float        # 阈值（pct 口径 0~1；basis=value 时是因子自己的量纲）
    neg: bool = False   # 逻辑非
    basis: str = "pct"  # 叶子口径：pct（滚动分位）/ value（原始值）
    factor: str = ""    # 因子注册名（`timings/factors` 的 name）
    params_key: tuple = ()  # 因子参数（`((k, v), …)`，有序元组以便哈希）

    def text(self) -> str:
        body = f"{self.label} {_SYM[self.cmp]} {self.value:g}"
        return f"非({body})" if self.neg else body

    def params(self) -> dict:
        return {k: param_value for k, param_value in self.params_key}


#: DNF：或项（tuple）× 合取项（frozenset）；空 tuple = 恒假，含空 frozenset = 恒真
DNF = Sequence[frozenset]

#: 恒真 / 恒假
TRUE: frozenset = frozenset()
FALSE_DNF: tuple = ()


# --------------------------------------------------------------------------- #
# 一、护栏（真身 config/timings/gates.yaml::s5_rule_learn）
# --------------------------------------------------------------------------- #
_LIMITS_CACHE: dict = {}


def default_limits() -> dict:
    """读一次 `s5_rule_learn` 护栏（`load_gates` 精确键集校验过），进程内缓存。

    不在模块 import 期读盘：`timings.expr` 会被信号门面 import，import 期读配置会让
    「只想用纯函数」的调用方也被迫依赖完整配置树。
    """
    if not _LIMITS_CACHE:
        from timings.config.params import load_gates
        block = dict(load_gates()["s5_rule_learn"])
        _LIMITS_CACHE.update({k: block[k] for k in LIMIT_KEYS})
        _LIMITS_CACHE.update({k: param_value for k, param_value in block.items() if k not in LIMIT_KEYS})
    return dict(_LIMITS_CACHE)


def _limits(limits: Optional[Mapping] = None) -> dict:
    """取护栏：显式传入优先（便于单测），否则走配置。"""
    if limits is not None:
        out = default_limits()
        out.update({k: limits[k] for k in limits})
        return out
    return default_limits()


def _check_size(dnf: DNF, *, where: str, lim: Mapping) -> None:
    """规模护栏：项数 / 项内字面量数 / 不同字面量数（超限即报错，不静默截断）。"""
    terms = len(dnf)
    if terms > int(lim["max_terms"]):
        raise SystemExit(
            f"[timings] {where}: 或项数 {terms} 超过 max_terms={lim['max_terms']}"
            "（真身 config/timings/gates.yaml::s5_rule_learn）；请缩小阈值网格或简化表达式")
    for dnf_term in dnf:
        if len(dnf_term) > int(lim["max_leaves"]):
            raise SystemExit(
                f"[timings] {where}: 某个与项含 {len(dnf_term)} 个字面量，超过 "
                f"max_leaves={lim['max_leaves']}；请拆成多个档或减少条件")
    n_lit = len({lit for dnf_term in dnf for lit in dnf_term})
    if n_lit > int(lim["max_literals"]):
        raise SystemExit(
            f"[timings] {where}: 不同字面量 {n_lit} 个，超过 max_literals={lim['max_literals']}"
            "；请缩小 `literal_grid`（因子 × 阈值档）")


# --------------------------------------------------------------------------- #
# 二、化简与包含判定（纯布尔代数，不承担"学习"职责）
# --------------------------------------------------------------------------- #
def _contradictory(term: frozenset) -> bool:
    """项内同时出现 `x` 与 `非(x)` → 该合取项恒假。"""
    seen = set()
    for lit in term:
        key = (lit.label, lit.cmp, float(lit.value), lit.basis)
        if key in seen:
            return True
        seen.add(key)
    return False


def _sort_key(term: frozenset) -> tuple:
    return (len(term), tuple(sorted((literal_item.label, literal_item.cmp, float(literal_item.value), literal_item.neg) for literal_item in term)))


def simplify(dnf: Iterable[frozenset]) -> tuple:
    """去矛盾项、去重复项、吸收律（被别的项包含的项删除）、确定性排序。

    吸收律：`A OR (A AND B) = A`——若 `t1 ⊆ t2`，则 `t2` 冗余。删除后语义不变，
    这也是"学出来的规则可读"的关键一步。
    """
    terms = []
    for dnf_term in dnf:
        term_set = frozenset(dnf_term) if not isinstance(dnf_term, frozenset) else dnf_term
        if _contradictory(term_set):
            continue
        terms.append(term_set)
    uniq = sorted(set(terms), key=_sort_key)
    keep = []
    for i, dnf_term in enumerate(uniq):
        if any(o < dnf_term for o in uniq if o is not dnf_term):
            continue
        keep.append(dnf_term)
    return tuple(keep)


def _and_dnf(a: DNF, b: DNF, *, where: str, lim: Mapping) -> tuple:
    """合取两个 DNF（分配律）：`(t1 OR t2) AND (s1 OR s2)` → 交叉相乘。"""
    if not a or not b:
        return FALSE_DNF
    out = []
    for t1 in a:
        for t2 in b:
            merged = t1 | t2
            if _contradictory(merged):
                continue
            out.append(merged)
    simplified = simplify(out)
    _check_size(simplified, where=where, lim=lim)
    return simplified


def _or_dnf(a: DNF, b: DNF, *, where: str, lim: Mapping) -> tuple:
    """析取两个 DNF：直接合并后化简。"""
    simplified = simplify(list(a) + list(b))
    _check_size(simplified, where=where, lim=lim)
    return simplified


def negate_literal(lit: Literal) -> Literal:
    return lit._replace(neg=not lit.neg)


def not_dnf(dnf: DNF, *, where: str, lim: Mapping) -> tuple:
    """逻辑非（De Morgan）：`NOT(t1 OR t2) = NOT(t1) AND NOT(t2)`，`NOT(AND l) = OR NOT(l)`。"""
    if not dnf:                      # 恒假 → 非 → 恒真
        return (TRUE,)
    if dnf == (TRUE,):               # 恒真 → 非 → 恒假
        return FALSE_DNF
    acc: tuple = (TRUE,)
    for term in dnf:
        neg_term = tuple(frozenset([negate_literal(literal_item)]) for literal_item in term) if term else FALSE_DNF
        acc = _and_dnf(acc, neg_term, where=where, lim=lim)
    return acc


def implies(a: DNF, b: DNF) -> bool:
    """`a` 是否蕴含 `b`（DNF 项集包含判定）。

    判定：`a ⇒ b` 当且仅当 `a` 的每个合取项都被 `b` 的某个合取项**包含**（子集）。
    这是标准的项集包含准则；`a` 恒假 → 恒真；`b` 含空项（恒真）→ 恒真。
    用途：档位嵌套审计（`C_i ⇒ C_{i+1}`）与测试断言，**不用于学习**。
    """
    if not a:
        return True
    if any(len(term) == 0 for term in b):
        return True
    return all(any(set(term).issubset(set(dnf_term)) for term in b) for dnf_term in a)


# --------------------------------------------------------------------------- #
# 三、解析（嵌套配置 → DNF）与叶子校验
# --------------------------------------------------------------------------- #
def _err(where: str, msg: str) -> SystemExit:
    return SystemExit(f"[timings] {where}: {msg}")


def _check_keys(raw: Mapping, op: str, *, where: str) -> None:
    """键集校验：多键一律报错；缺键只有「叶子可选键」允许。

    叶子的 `factor_params` / `basis` 可省（前者缺省 = 空参因子，后者缺省 = `pct` 分位口径），
    其余算子（`cmp` / `and` / `or` / `not`）必须**恰好**写全——少一个键就是半个语义。
    """
    allowed = _KEYS[op]
    if op == "factor":
        extra = [k for k in raw if k not in allowed]
        if "factor" not in raw:
            raise _err(where, f"叶子缺 factor（可选因子见 `timings/factors/`）")
        if extra:
            raise _err(where, f"因子叶子出现未知键 {extra}；只接受 {list(allowed)}")
        return
    missing = [k for k in allowed if k not in raw]
    extra = [k for k in raw if k not in allowed]
    if missing or extra:
        raise _err(where,
                   f"算子 {op!r} 的键不完整：" + (f"缺 {missing}；" if missing else "")
                   + (f"多了 {extra}；" if extra else "") + f"只接受 {list(allowed)}")


def parse_literal(raw: Mapping, *, where: str, norm_window: int) -> Literal:
    """解析一个 `cmp` 节点 → `Literal`（`of` 必须是因子叶子）。"""
    if not isinstance(raw, Mapping):
        raise _err(where, f"cmp 节点必须是映射，收到 {type(raw).__name__}")
    _check_keys(raw, "cmp", where=where)
    op = str(raw["cmp"]).strip().lower()
    if op not in CMP_OPS:
        raise _err(f"{where}.cmp", f"未知比较符 {raw['cmp']!r}；只允许 {list(CMP_OPS)}")
    cut_value = raw["cut"]
    if isinstance(cut_value, bool) or not isinstance(cut_value, (int, float)):
        raise _err(f"{where}.value", f"阈值必须是数值，收到 {cut_value!r}"
                                     "（pct 口径写 0~1；不要加引号、不要写表达式）")
    cut_value = float(cut_value)
    if not np.isfinite(cut_value):
        raise _err(f"{where}.value", f"阈值必须是有限数，收到 {cut_value!r}")
    leaf = raw["of"]
    if not isinstance(leaf, Mapping) or str(leaf.get("op")) != "factor":
        raise _err(f"{where}.of",
                   "cmp 的子节点必须是因子叶子 {op: factor, factor, factor_params, basis}"
                   "（本轮没有线性合成，所以阈值化只作用于单个因子）")
    _check_keys(leaf, "factor", where=f"{where}.of")
    name = str(leaf["factor"])
    spec = _factors.get_factor(name)
    fparams = _factors.check_params(spec, dict(leaf.get("factor_params") or {}))
    basis = str(leaf.get("basis") or "pct").strip().lower()
    if basis not in BASIS_OPS:
        raise _err(f"{where}.of.basis", f"未知口径 {leaf.get('basis')!r}；只允许 {list(BASIS_OPS)}")
    if basis != "pct":
        raise _err(f"{where}.of.basis",
                   "本轮只支持 `basis: pct`（滚动分位）：原始值口径（value）需要额外的原值矩阵，"
                   "尚未接入预研链路。要让绝对阈值参与判定，请先用分位近似，或把该因子写进 "
                   "`composite` 老路径")
    label = _factors.instance_label(spec.name, fparams, int(norm_window))
    pkey = tuple(sorted((str(k), param_value) for k, param_value in fparams.items()))
    return Literal(label=label, cmp=op, value=cut_value, neg=False, basis=basis,
                   factor=spec.name, params_key=pkey)


def parse(raw: Mapping, *, where: str = "params.levels", norm_window: int,
          limits: Optional[Mapping] = None) -> tuple:
    """嵌套 `{op: and|or|not|cmp}` 配置 → 化简后的 `DNF`（构造期校验全部跑完）。"""
    lim = _limits(limits)
    dnf = _parse(raw, where=where, norm_window=int(norm_window), lim=lim)
    _check_size(dnf, where=where, lim=lim)
    return dnf


def _parse(raw: Mapping, *, where: str, norm_window: int,
           lim: Mapping) -> tuple:
    if not isinstance(raw, Mapping):
        raise _err(where, f"表达式节点必须是映射，收到 {type(raw).__name__}")
    op = str(raw.get("op") or "").strip().lower()
    if not op:
        raise _err(where, "缺 op（只允许 factor / cmp / and / or / not）")
    if op == "factor":
        raise _err(where, "因子叶子不能直接作为档位条件：必须先 `cmp` 阈值化"
                          "（布尔组合只吃 0/1，连续值进 and/or 没有定义）")
    if op == "cmp":
        lit = parse_literal(raw, where=where, norm_window=norm_window)
        return (frozenset([lit]),)
    if op in ("and", "or"):
        _check_keys(raw, op, where=where)
        kids = raw["of"]
        if not isinstance(kids, (list, tuple)) or len(kids) < 2:
            raise _err(f"{where}.of", f"{op} 至少需要两个子节点（收到 {type(kids).__name__}）")
        acc = None
        for i, kid in enumerate(kids):
            sub = _parse(kid, where=f"{where}.of[{i}]", norm_window=norm_window, lim=lim)
            if acc is None:
                acc = sub
            elif op == "and":
                acc = _and_dnf(acc, sub, where=where, lim=lim)
            else:
                acc = _or_dnf(acc, sub, where=where, lim=lim)
        return acc
    if op == "not":
        _check_keys(raw, "not", where=where)
        sub = _parse(raw["of"], where=f"{where}.of", norm_window=norm_window, lim=lim)
        return not_dnf(sub, where=where, lim=lim)
    raise _err(where, f"未知算子 {op!r}；只允许 ['factor', 'cmp', 'and', 'or', 'not']"
                      "（加法合成走老路径 signal: composite）")


# --------------------------------------------------------------------------- #
# 四、求值（Kleene 三值，全向量化）
# --------------------------------------------------------------------------- #
def _index_of(columns: Mapping, index: Any = None) -> pd.Index:
    if index is not None:
        return pd.Index([str(i) for i in index])
    if isinstance(columns, pd.DataFrame):
        return pd.Index([str(i) for i in columns.index])
    for column_map in columns.values():
        return pd.Index([str(i) for i in pd.Series(column_map).index])
    return pd.Index([])


def literal_mask(lit: Literal, columns: Mapping,
                 index: Any = None) -> np.ndarray:
    """一个字面量 → 0/1/NaN 数组（NaN = 该日数据缺失，**不判 False**）。"""
    index_axis = _index_of(columns, index)
    if isinstance(columns, pd.DataFrame):
        series = columns[lit.label] if lit.label in columns.columns else None
    else:
        series = columns.get(lit.label)
    if series is None:
        raise SystemExit(
            f"[timings] 表达式引用的因子实例 {lit.label!r} 不在数据里"
            "（`factors.candidates` 必须包含它；线上要能从 ctx 算出同一实例）")
    vals = pd.Series(series, dtype="float64").reindex(index_axis).to_numpy(dtype="float64")
    with np.errstate(invalid="ignore"):
        mask_values = _CMP_FN[lit.cmp](vals, float(lit.value)).astype("float64")
    mask_values[~np.isfinite(vals)] = np.nan
    if lit.neg:
        mask_values = 1.0 - mask_values          # NaN 保持 NaN
    return mask_values


def _and3(stack: np.ndarray) -> np.ndarray:
    """Kleene AND：有 False → False；否则有 NaN → NaN；否则 True。"""
    has_false = np.any(stack == 0.0, axis=0)
    has_nan = np.any(np.isnan(stack), axis=0)
    return np.where(has_false, 0.0, np.where(has_nan, np.nan, 1.0))


def _or3(stack: np.ndarray) -> np.ndarray:
    """Kleene OR：有 True → True；否则有 NaN → NaN；否则 False。"""
    has_true = np.any(stack == 1.0, axis=0)
    has_nan = np.any(np.isnan(stack), axis=0)
    return np.where(has_true, 1.0, np.where(has_nan, np.nan, 0.0))


def eval_dnf(dnf: DNF, columns: Mapping,
             index: Any = None) -> pd.Series:
    """DNF → 0/1/NaN 序列（index = 交易日）。

    `columns` 可以是 `pd.DataFrame`（列 = 实例 label）或 `{label: Series}`。
    空 DNF（恒假）返回全 0；含空项（恒真）返回全 1。
    """
    index_axis = _index_of(columns, index)
    cache: dict = {}

    def mask(lit: Literal) -> np.ndarray:
        if lit not in cache:
            cache[lit] = literal_mask(lit, columns, index_axis)
        return cache[lit]

    if not dnf:
        return pd.Series(np.zeros(len(index_axis), dtype="float64"), index=index_axis, dtype="float64")
    term_vals = []
    for term in dnf:
        if not term:
            return pd.Series(np.ones(len(index_axis), dtype="float64"), index=index_axis, dtype="float64")
        stack = np.vstack([mask(lit) for lit in sorted(term, key=_sort_key_lit)])
        term_vals.append(stack[0] if stack.shape[0] == 1 else _and3(stack))
    out = term_vals[0] if len(term_vals) == 1 else _or3(np.vstack(term_vals))
    return pd.Series(np.asarray(out, dtype="float64"), index=index_axis, dtype="float64")


def _sort_key_lit(lit: Literal) -> tuple:
    return (lit.label, lit.cmp, float(lit.value), lit.neg, lit.basis)


# --------------------------------------------------------------------------- #
# 五、描述与摘要（日志 / 报告 / 变体名统一走这里）
# --------------------------------------------------------------------------- #
def literal_text(lit: Literal) -> str:
    return lit.text()


def describe_dnf(dnf: DNF, *, empty: str = "从不触发", true: str = "恒成立") -> str:
    """人话描述：`(A < 0.1 且 B < 0.2) 或 (C < 0.05)`。"""
    if not dnf:
        return empty
    if any(len(dnf_term) == 0 for dnf_term in dnf):
        return true
    parts = []
    for term in dnf:
        lits = " 且 ".join(literal_text(literal_item) for literal_item in sorted(term, key=_sort_key_lit))
        parts.append(lits if len(term) == 1 else f"({lits})")
    return " 或 ".join(parts)


def dnf_summary(dnf: DNF, max_len: int = 40) -> str:
    """紧凑确定性摘要（**含阈值**），用于变体名与缓存键的肉眼可辨部分。

    形如 `2项3字面量:drawdown(window=250)@252 < 0.1#a1b2c3`；`#` 后是规范化内容的
    md5 前 6 位——保证「阈值改了但长度没变」也不会撞名。
    """
    if not dnf:
        return "恒假"
    if any(len(dnf_term) == 0 for dnf_term in dnf):
        return "恒真"
    body = describe_dnf(dnf)
    digest = hashlib.md5(repr(sorted((sorted(_sort_key_lit(literal_item) for literal_item in dnf_term) for dnf_term in dnf))).encode()
                         ).hexdigest()[:6]
    head = f"{len(dnf)}项{len({literal_item for dnf_term in dnf for literal_item in dnf_term})}字面量:"
    text = head + body
    if len(text) > max_len:
        text = text[: max_len - 7] + "…"
    return f"{text}#{digest}"


def to_condition(dnf: DNF) -> dict:
    """DNF → 可直接粘回 `params.levels[i].of` 的嵌套配置（冻结闭环）。

    字面量自带 `factor / params_key`，因此冻结不需要外部实例表；
    从分位矩阵建出来的字面量若没补这两项，这里直接报错（不猜）。
    """
    if any(len(dnf_term) == 0 for dnf_term in dnf):
        raise SystemExit("[timings] 恒真条件不需要写 `of`：请把它写成最后一档（只写 pos）")
    if not dnf:
        raise SystemExit("[timings] 恒假条件（空 DNF）无法冻结成配置；请删除该档")
    terms = []
    for term in dnf:
        lits = [_literal_to_cfg(literal_item) for literal_item in sorted(term, key=_sort_key_lit)]
        terms.append(lits[0] if len(lits) == 1 else {"op": "and", "of": lits})
    return terms[0] if len(terms) == 1 else {"op": "or", "of": terms}


def _literal_to_cfg(lit: Literal) -> dict:
    if not lit.factor:
        raise SystemExit(
            f"[timings] 无法把字面量冻结回配置：{lit.label!r} 缺 factor/params\n"
            "  ——从分位矩阵建字面量时必须传 `instances` 补齐（见 rule_learn.literal_matrix）")
    node = {
        "op": "cmp",
        "cmp": lit.cmp,
        "cut": float(lit.value),
        "of": {"op": "factor", "factor": str(lit.factor),
               "factor_params": lit.params(), "basis": str(lit.basis)},
    }
    return {"op": "not", "of": node} if lit.neg else node


__all__ = [
    "BASIS_OPS", "CMP_OPS", "DNF", "FALSE_DNF", "LIMIT_KEYS", "Literal", "TRUE",
    "default_limits", "describe_dnf", "dnf_summary", "eval_dnf", "implies", "literal_mask",
    "literal_text", "negate_literal", "not_dnf", "parse", "parse_literal", "simplify",
    "to_condition",
]
