# -*- coding: utf-8 -*-
"""统一因子库的**静态与一致性校验**（长期运维脚本；`scripts/smoke.py` 会调用它）。

跑法：`python scripts/check_factor_library.py`

检查项（全部机械、失败即非零退出）：

1. **装载与契约**：`config/factor_library/**` 每条是一个 `FactorDecl`（11 字段）、
   `category` 与文件名主干一致、id 全局唯一、字段取值域合法
   （由 `common.factor_operator.dual_form.decl / catalog` 保证）。
2. **双向覆盖**：
   * 选股侧：`catalog.equity_view()` ⇔ `LIBRARY` 声明（漏登记 / 多登记都报）；
   * 择时侧：`catalog.timing_view()` ⇔ `FACTOR_REGISTRY`（含 `params` 键集恰好相等）。
3. **双形态 ⇒ 公式已下沉**：`equity` 与 `timing` 同时非空的 id 必须在
   `common.factor_operator.factors.FORMULAS` 里（catalog 装载期已拦，这里再核一次）。
4. **能力一致性**：对每个「双形态」因子扫描计算体，命中跨列算子即报（fail-closed）；
   对每个「只在选股侧」的列内可算因子，提示「可以下沉成双形态」（告警不失败）。
5. **数值一致性**：13 个双形态因子在**合成面板**上算一次、再把同一列单独算一次，
   要求 `atol=1e-6` 逐位一致（面板取单列 ≡ 单列单独算）。
6. **下线清单**：已下线的旧择时 id 不得再出现在注册表里；改名后的 id 必须在册。
7. **词表唯一真身**：`common.vocab` 是数据集 / 频率 / 子类词表的唯一真身
   （`FREQS` / `DEFAULT_FREQ` / `INPUT_DATASETS` / `FACTOR_CATEGORIES`）；
   策略层 `factors.enums` 必须 re-export 同一对象（本地重定义即判红）。
8. **文本引用一致性**：`src/` / `config/` / `experiment/keep/train_template/` 的注释、docstring、
   报错文案与 YAML 示例里出现的因子 id（`factors: [...]` 清单、`f_<id>.parquet` 文件名）必须命中
   注册表，改名旧名（`RENAMED_EQUITY_IDS`）一律判红——只改代码不改文字，读者照抄示例就会拿到
   非法配置。`docs/` **不在扫描范围**：那里有下线墓碑与历史实测表，旧文件名是历史事实。
"""
from __future__ import annotations

import os
import re
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.factor_operator import factors as dual  # noqa: E402
from common.factor_operator.dual_form import capability, catalog  # noqa: E402
from equity_selection.multifactor.factors import enums  # noqa: E402
from equity_selection.multifactor.factor_library import LIBRARY  # noqa: E402
from timings.factors import FACTOR_REGISTRY, check_params  # noqa: E402

#: 2026-11-19 起**不再下线任何因子**：凡「与选股侧同名但口径不同」的择时因子一律改名
#: （用户决议：一个 id 只能对应一个公式；改名保两侧读数都不变，历史实验只需同步引用）。
DEPRECATED_TIMING_IDS: tuple[str, ...] = ()
#: 撞名不同义后改名的择时 id（原 id → 新 id）
RENAMED_TIMING_IDS = {
    "atr": "atr_wilder",
    "adx": "adx_wilder",
    "macd": "macd_ts",
    "volume_ratio": "vol_ratio_ma5_20",
    "downside_vol": "downside_vol_rms",
    "vol": "vol_ts",
    "momentum": "momentum_ts",
    "long_momentum": "long_momentum_ts",
    "rsi": "rsi_ts",
    "ma_dev": "ma_dev_ts",
    "ma_slope": "ma_slope_ts",
    "boll_pos": "boll_pos_ts",
}

#: 选股侧改名的 id（原 id → 新 id）。**只服务下面的文本守卫**（`check_text_ids`），运行期不读；
#: 每次改名追加一行——旧名重新出现在注释 / 文案 / 示例里即判红（读者照抄示例会拿到非法配置）。
RENAMED_EQUITY_IDS = {
    "core_size": "small_cap_total_mv",
    "core_bm": "book_to_price_ln",
    "core_lowprice": "low_price_ln",
}

#: 文本守卫的扫描根（相对仓库根）。**不含 `docs/`**：文档只写现役文件名，不靠扫描兜底。
_TRACE_ROOTS = ("src", "config", os.path.join("experiment", "keep", "train_template"))
_TRACE_EXTS = (".py", ".yaml", ".yml")
#: `factors: [...]` 清单里允许的**非 id** token（前缀匹配）：候选选择器与通配。
_TRACE_TOKEN_PREFIXES = ("all", "kind:", "category:", "freq:", "set:", "*")
#: 示例里的占位符（`factors: [a, b]` 这类），不当成因子 id。
_TRACE_PLACEHOLDERS = frozenset({"a", "b", "n", "x", "y", "foo", "bar", "xxx", "yyy"})
_TRACE_LIST_RE = re.compile(r"factors\s*[:=]\s*\[([^\]\}]*)\]")
#: `f_<id>.parquet`；前面的 lookbehind 让 `etf_list` / `sf_month` 这类不算 `f_` 前缀命中。
_TRACE_FILE_RE = re.compile(r"(?<![A-Za-z0-9_])f_([a-z][a-z0-9_]*)\.parquet")

_TOL = 1e-6
_N_DAYS, _N_CODES = 40, 5


def _synthetic_frames(seed: int = 7) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """合成一份行情：返回（单标的帧, 面板 ctx）。"""
    rng = np.random.RandomState(seed)
    days = [f"2026{i:04d}" for i in range(1, _N_DAYS + 1)]
    steps = rng.normal(0, 0.01, size=(_N_DAYS, _N_CODES)).cumsum(axis=0)
    close = pd.DataFrame(100.0 * np.exp(steps), index=days,
                         columns=[f"s{i}" for i in range(_N_CODES)])
    high = close * (1.0 + rng.uniform(0, 0.01, size=close.shape))
    low = close * (1.0 - rng.uniform(0, 0.01, size=close.shape))
    open_ = close.shift(1).fillna(close.iloc[0])
    volume = pd.DataFrame(rng.uniform(1e5, 5e5, size=close.shape), index=days, columns=close.columns)
    amount = volume * close
    single = pd.DataFrame({"open": open_.iloc[:, 0], "high": high.iloc[:, 0],
                           "low": low.iloc[:, 0], "close": close.iloc[:, 0],
                           "vol": volume.iloc[:, 0], "amount": amount.iloc[:, 0]})
    ctx = {"open": open_, "high": high, "low": low, "close": close,
           "volume": volume, "amount": amount, "nav": close,
           "returns": close.pct_change(fill_method=None)}
    return single, ctx


#: 双形态因子的参数（与 `config/factor_library` 里的 `timing.params` 同口径；窗口取整窗口，
#: 使面板与单列都用同一个 `min_periods`，比较的是公式本身而不是预热差异）
_DUAL_PARAMS = {
    "dmi": {"window": 14},
    "channel_breakout": {"window": 20},
    "ma_abs": {"window": 20, "band": 0.0},
    "kdj": {"n": 9, "k_smooth": 3, "d_smooth": 3},
    "williams_r": {"window": 14},
    "boll_width": {"window": 20, "k": 2.0},
    "vol_abs": {"window": 20, "cap": 0.40},
    "range_pos": {"window": 20},
    "drawdown": {"window": 20},
    "nav_dd": {"window": 20},
    "obv": {"window": 20},
    "mfi": {"window": 14},
    "pv_corr": {"window": 20},
}


def _dual_args(fid: str, ctx: dict, min_periods: int) -> dict:
    """按因子挑输入列（面板与单列共用同一份映射）。"""
    table = {
        "dmi": ("high", "low", "close"),
        "channel_breakout": ("close",),
        "ma_abs": ("close",),
        "kdj": ("high", "low", "close"),
        "williams_r": ("high", "low", "close"),
        "boll_width": ("close",),
        "vol_abs": ("close",),
        "range_pos": ("high", "low", "close"),
        "drawdown": ("close",),
        "nav_dd": ("nav",),
        "obv": ("close", "volume"),
        "mfi": ("high", "low", "close", "volume"),
        "pv_corr": ("close", "volume"),
    }[fid]
    args = {name: ctx[name] for name in table}
    return {"args": args, "kwargs": {**_DUAL_PARAMS[fid], "min_periods": min_periods}}


def check_coverage(problems: list[str]) -> None:
    equity_ids = set(catalog.equity_ids())
    decl_ids = set(LIBRARY.declarations)
    if equity_ids - decl_ids:
        problems.append(f"因子库登记了选股声明里不存在的因子：{sorted(equity_ids - decl_ids)[:8]}")
    if decl_ids - equity_ids:
        problems.append(f"这些选股声明在因子库里没有 equity_selection 条目：{sorted(decl_ids - equity_ids)[:8]}"
                        f"（共 {len(decl_ids - equity_ids)} 个；逐因子全显式）")

    timing_ids = set(catalog.timing_ids())
    registry_ids = set(FACTOR_REGISTRY)
    if timing_ids - registry_ids:
        problems.append(f"因子库登记了择时注册表里不存在的因子：{sorted(timing_ids - registry_ids)[:8]}")
    if registry_ids - timing_ids:
        problems.append(f"这些择时因子在因子库里没有 timing 块：{sorted(registry_ids - timing_ids)[:8]}")

    for fid in sorted(timing_ids & registry_ids):
        try:
            check_params(FACTOR_REGISTRY[fid], dict(catalog.entry(fid).timing["params"]))
        except SystemExit as exc:
            problems.append(f"{fid}: timing.params 与 @register 声明不符：{exc}")


def check_capability(problems: list[str], warnings: list[str]) -> None:
    for fid in catalog.dual_ids():
        result = capability.scan_callable(dual.get(fid))
        if not result["capable"]:
            problems.append(
                f"{fid} 登记为双形态，但公式体命中跨列算子 {result['hits']}："
                f"单序列上会退化，不能进择时（fail-closed）")
    for fid in catalog.equity_ids():
        if catalog.entry(fid).timing is not None:
            continue
        func = None
        try:
            func = LIBRARY.factor(fid).fn
        except Exception:                       # 公式不可得时略过（另有 validate_all 兜底）
            continue
        result = capability.scan_callable(func)
        if result["capable"]:
            warnings.append(f"{fid} 是列内可算的，但目前 timing: null（可考虑下沉成双形态）")


def check_numeric(problems: list[str]) -> None:
    single, ctx = _synthetic_frames()
    for fid in sorted(dual.FORMULAS):
        params = _DUAL_PARAMS[fid]
        windows = [int(v) for v in params.values() if isinstance(v, int)]
        min_periods = max(2, min(windows) if windows else 20)
        panel_args = _dual_args(fid, ctx, min_periods)
        try:
            panel = dual.get(fid)(**panel_args["args"], **panel_args["kwargs"])
        except Exception as exc:                # noqa: BLE001 - 汇总成问题清单
            problems.append(f"{fid}: 面板计算失败：{type(exc).__name__}: {exc}")
            continue
        col = ctx["close"].columns[0]
        one_args = {name: series[col] for name, series in panel_args["args"].items()}
        try:
            one = dual.get(fid)(**one_args, **panel_args["kwargs"])
        except Exception as exc:                # noqa: BLE001
            problems.append(f"{fid}: 单列计算失败：{type(exc).__name__}: {exc}")
            continue
        left = np.asarray(panel[col] if isinstance(panel, pd.DataFrame) else panel, dtype="float64")
        right = np.asarray(one, dtype="float64")
        if left.shape != right.shape:
            problems.append(f"{fid}: 面板列与单列形状不同 {left.shape} vs {right.shape}")
            continue
        mask = np.isfinite(left) & np.isfinite(right)
        if mask.sum() == 0:
            problems.append(f"{fid}: 面板列与单列都没有有效值（合成样本太短？）")
            continue
        gap = float(np.max(np.abs(left[mask] - right[mask])))
        if gap > _TOL:
            problems.append(f"{fid}: 面板取单列与单列单独算不一致（max|Δ|={gap:.3e} > {_TOL:g}）")


def check_vocab(problems: list[str]) -> None:
    """词表只有一个真身 `common.vocab`：策略层 `factors.enums` 必须引用同一对象。"""
    from common import vocab

    pairs = (
        ("FREQS", enums.FREQS, vocab.FREQS),
        ("DEFAULT_FREQ", enums.DEFAULT_FREQ, vocab.DEFAULT_FREQ),
        ("INPUT_DATASETS", enums.INPUT_DATASETS, vocab.INPUT_DATASETS),
        ("FACTOR_CATEGORIES", enums.FACTOR_CATEGORIES, vocab.FACTOR_CATEGORIES),
    )
    for name, in_enums, in_vocab in pairs:
        if in_enums is not in_vocab:
            problems.append(
                f"词表 {name} 不在 `common.vocab`：策略层重新定义了一份（必须 re-export 同一对象）")


def check_deprecated(problems: list[str]) -> None:
    registry_ids = set(FACTOR_REGISTRY)
    still = [fid for fid in DEPRECATED_TIMING_IDS if fid in registry_ids]
    if still:
        problems.append(f"已下线的旧择时因子仍在注册表里：{still}")
    for old, new in RENAMED_TIMING_IDS.items():
        if new not in registry_ids:
            problems.append(f"改名后的择时因子 {new!r}（原 {old!r}）不在注册表里")


def check_text_ids(problems: list[str]) -> None:
    """注释 / docstring / 报错文案 / YAML 示例里写的因子 id 必须存在于注册表。

    改 id 只改代码、不改文字，是本项目最常见的事故形态：读者照抄示例里的旧 id 会直接
    `SystemExit`（未知因子），而代码本身「跑得通」，所以没人发现。三条规则（纯文本，零 import）：

      1. `factors: [...]` 清单：逐 token 比注册表（跳过 `{...}` 字典形态与占位符）；
      2. `f_<id>.parquet` 文件名：`<id>` 必须在注册表里；
      3. `RENAMED_EQUITY_IDS` 的旧名：出现即红，并给出新名。

    为什么**不做**「全量 snake_case token 扫描」：`top_n` / `weight_schema` 之类同样是 snake_case，
    全量比对的误报量会让这条检查失去意义；散文里裸提到的旧 id 交给规则 3 兜。
    `docs/` 不扫描（历史事实，见 `_TRACE_ROOTS` 注释）。
    """
    registry = set(LIBRARY.ids()) | set(FACTOR_REGISTRY)
    root = os.path.dirname(_SRC)
    files: list[str] = []
    for top in _TRACE_ROOTS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(root, top)):
            dirnames[:] = [name for name in dirnames if name != "__pycache__"]
            files += [os.path.join(dirpath, name) for name in filenames
                      if name.endswith(_TRACE_EXTS)]
    for path in sorted(files):
        rel = os.path.relpath(path, root)
        try:
            lines = open(path, encoding="utf-8").read().splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        in_rename_map = False
        for lineno, line in enumerate(lines, 1):
            if in_rename_map:                 # 改名映射表自己的条目不算「还在用旧名」
                in_rename_map = not line.strip().startswith("}")
                continue
            if re.search(r"RENAMED_\w*IDS\s*=\s*\{", line):
                in_rename_map = True
                continue
            for match in _TRACE_LIST_RE.finditer(line):
                body = match.group(1)
                if "{" in body or "…" in body or "..." in body:
                    continue                  # 字典形态 / 省略号：不是纯 id 清单
                for raw in body.split(","):
                    token = raw.strip().strip("`'\"")
                    if not token or token.startswith(_TRACE_TOKEN_PREFIXES) or "@" in token:
                        continue
                    if token in _TRACE_PLACEHOLDERS or not re.fullmatch(r"[a-z][a-z0-9_]*", token):
                        continue
                    if token not in registry:
                        problems.append(f"{rel}:{lineno} 因子清单里的 {token!r} 不在注册表"
                                        f"（id 已改名或写错，请写现行 id）")
            for match in _TRACE_FILE_RE.finditer(line):
                stem = match.group(1)
                if stem not in registry:
                    problems.append(f"{rel}:{lineno} 面板文件名 f_{stem}.parquet 的 id 不在注册表"
                                    f"（id 已改名或写错）")
            for old, new in RENAMED_EQUITY_IDS.items():
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", line):
                    problems.append(f"{rel}:{lineno} 仍在使用旧因子名 {old!r}（现名 {new!r}）")


def main() -> int:
    problems: list[str] = []
    warnings: list[str] = []
    catalog.load(force=True)
    print(f"[factor-library] {catalog.describe()}")
    print(f"[factor-library] 声明 {len(LIBRARY.declarations)} 条 · 择时注册 {len(FACTOR_REGISTRY)} 个")

    if "--list-pending" in sys.argv:
        for message in warnings:
            print(message)
        return 0

    check_coverage(problems)
    check_capability(problems, warnings)
    check_numeric(problems)
    check_deprecated(problems)
    check_text_ids(problems)
    check_vocab(problems)

    if warnings:
        by_kind: dict[str, int] = {}
        for message in warnings:
            head = message.split(" ")[0]
            by_kind[head] = by_kind.get(head, 0) + 1
        print(f"[factor-library] ⚠️  {len(warnings)} 个列内可算因子仍是 timing: null"
              f"（分批下沉，逐条见 `python scripts/check_factor_library.py --list-pending`）")

    if problems:
        print(f"[factor-library] ✗ {len(problems)} 个问题：", file=sys.stderr)
        for message in problems:
            print(f"  · {message}", file=sys.stderr)
        return 1
    print("[factor-library] ✓ 键集/覆盖/能力/一致性/下线清单/文本 id 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
