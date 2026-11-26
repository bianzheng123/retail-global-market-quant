#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md（1.5 节「梯级验证流程 L0~L3」）

dev_check：**开发期梯级体检**——改完 `src/` 不再重跑全链路（15~20 分钟），按级别跑到
「能证明这次改动没坏」的最低一级即可。四级递进，失败即停，末行出汇总表。

| 级别 | 验什么 | 谁在跑 | 耗时 |
|---|---|---|---|
| L0 | 静态体检：语法 / import / 文档锚点 / 数据台账 / 模板同步 / 零脚本 / 池时效 / 缓存自检 | `scripts/smoke.py` | ~10s |
| L1 | 契约预演：派生配置合法、单变体单组合、池名单抽样、候选因子面板齐备 | 本脚本（纯读盘） | ~5s |
| L2 | 小样本链路：factors→screen→composite→backtest→strategy→report（**默认按改动只跑受影响的一段**） | `stages.execute_steps` | 见 §1.5（**screen 占 90%**；改 s6 约 1.5min、改 s7 约 40s） |
| L3 | 全量：原配置原样跑（含建池重建、全部回测组合） | `stages.execute_steps`（全段） | 15~20min |

**L2 = 快筛，不可作结论**：派生配置除缩窗口/折网格外，还把筛选最贵的两项折叠
（`screen.max_factors ≤ 6`、候选 `--candidates-cap`），
终端、派生 yaml 头部与报告标题都会标「dev 小样本·快筛·不可作结论」。
`screen` 阶段逐子阶段耗时见 `[screen][t] <阶段> <秒>s` 行与 `screen_*_report.json` 的 `timings`。

**派生规则（L2/L3 产物一律隔离，不碰正式实验目录）**：
  · 源 `experiment/<名>/train.yaml` 只读，派生配置写 `experiment/_dev/<名>/train.yaml`；
  · 缩时间窗（`pool.start` → 数据末端往前 `--years` 年）、网格各维只取首值
    （`strategy` / `backtest` / `composite` 折叠成单组合）、关掉基准对比；
  · **池不缩**：2026-10-31 起池 = 板块并集（不排序不截断），小样本只靠缩时间窗控制成本；
  · 跳过建池重建（`pool` 阶段不跑，池名单由 `equity_candidates.resolve.resolve_pool` 从已落盘的
    `board_pools/{main,gem}` 读取时施加）；
  · L2 产物 `experiment/_dev/<名>/{result,doc,predict.yaml}`，L3 产物落 `experiment/_dev/<名>/full/`。
  `experiment/` 已被 `.gitignore` 整体忽略（仅放行 `keep/`），`_dev/` 天然不入库。

用法：
  python scripts/dev_check.py                              # 默认 L0~L2，L2 按改动落点只跑受影响阶段
  python scripts/dev_check.py --level 0                    # 只跑静态体检（秒级）
  python scripts/dev_check.py --config experiment/xxx/train.yaml --level 2
  python scripts/dev_check.py --level 3                    # 加跑全量（15~20 分钟）
  python scripts/dev_check.py --keep-timings               # 保留全部择时档位（验择时代码时用）
  python scripts/dev_check.py --years 5                    # 想更接近真实规模（池恒为板块全量）
  python scripts/dev_check.py --candidates-cap 120          # 再压候选规模（默认 0 = 不缩）
  python scripts/dev_check.py --only s3_single_filter       # L2 只跑该步（其余阶段沿用上次产物）
  python scripts/dev_check.py --from-stage s6_backtest      # L2 从该步跑到末尾（改回测/报告时用）
  python scripts/dev_check.py --full                        # 关掉自动路由，L2 跑完整 7 段
  python scripts/dev_check.py --json                        # 额外落一份机器可读结果（含分步耗时）

**按改动路由（2026-11-13，默认开启 `--auto`）**：读 `git status --porcelain` 得到本次改动，
映射到阶段（`ROUTE_RULES`），**只跑命中的最小阶段及其下游**——上游没变就沿用上次产物。
改 `s6_backtest` → 只跑 s6→s7（约 1.5 分钟）；改 `docs|scripts|test` → 只跑 L0；
只改 `config/`（阈值）→ 跑到 L1（链路不变）。无法归类或命中口径层（`src/data` / `src/common`
/ 配置装载）时回退全跑。路由结论**必须打印**（跑了哪些 / 跳了哪些），不许静默。

退出码：0 = 跑到的那一级全部通过；1 = 有失败项（失败处已打印「下一步跑什么」）。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(_HERE)
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# L2 是小样本：门槛与正式档**完全同一份**（`config/equity_selection/multifactor/train.yaml`，
# 2026-11-13 起 `train.dev.yaml` 已删除）。`dev` 档现在只表示「样本小 → 把失败降级为告警」
# （`strategy_config.is_dev_profile()`），不放宽任何阈值。
# 必须在 import 任何 `equity_selection.multifactor.config` 之前设置；子进程经环境变量继承。
os.environ.setdefault("QUANT_CONFIG_PROFILE", "dev")

_VENV_PY = os.path.join(_WS, ".venv", "bin", "python")
PY = _VENV_PY if os.path.exists(_VENV_PY) else sys.executable

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from data.store import paths as config  # noqa: E402
from equity_candidates import EquityCandidates  # noqa: E402
from equity_candidates import resolve as pools_mod  # noqa: E402
from equity_selection.multifactor.stages import (  # noqa: E402
    STAGES, STEPS, execute_steps, load_inputs, resolve_step,
)
from equity_selection.multifactor.s6_backtest.combos import count_combos  # noqa: E402
#: 报告阶段的筛选证据（六份）——「至少一份」关系（s8 产物断言用）
SCREEN_REPORTS = ("screen_ic_report.json", "screen_stability_report.json",
                  "screen_factor_value_corr_report.json", "screen_ic_corr_report.json",
                  "screen_collinearity_report.json",
                  "screen_stratify_report.json")
from equity_selection.multifactor.config import artifacts as art  # noqa: E402
from equity_selection.multifactor.config import field_labels as fl  # noqa: E402
from equity_selection.config import grid_spec
from equity_selection.multifactor.config import presets  # noqa: E402
from equity_selection.multifactor.config import result_tables as rt  # noqa: E402
from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402
from common.util.io import load_yaml
from equity_selection.multifactor.config.adapter import (  # noqa: E402
    load_train_spec, parse_pool_spec,
)
from equity_selection.multifactor.factor_library import LIBRARY as catalog  # noqa: E402

DEV_ROOT = os.path.join(_WS, "experiment", "_dev")
DEFAULT_CONFIG = os.path.join(_WS, "experiment", "keep", "全因子库筛选_含小市值", "train.yaml")

MIN_TRADE_DAYS = 250          # 小样本窗口下限（再短 IC/择时都没意义）
SLOW_RATIO = 1.5              # 同档耗时超过上次 1.5 倍 → ⚠️（只警告不判失败）
MAX_TIMINGS_FOLDED = 8        # --keep-timings 时的组合数上限（超过就没必要在开发期跑）
HIST_KEEP = 20                # dev_check.json 保留最近 N 次

# ---- L2 快筛折叠（2026-11-01）--------------------------------------------- #
# L2 的作用是「验证链路能跑通 + 改动没崩」，**不是**判因子质量；而 screen 阶段占了
# L2 的约 90% 耗时（实测 1448s / 1667s）。因此把三项最贵的口径按固定值折叠：
#   · 增量裁决轮数：源配置 `max_factors: 50` 实测跑到 29 轮，每轮都要重读全部候选；
#   · 候选规模：`[all]` = 621 个面板，抽样保留每个大类的 base + 变体各一个；
# 全部经 `_Diffs` 记录并在终端与报告标题里标「快筛·不可作结论」。
# ⚠️ 2026-11-07：分层步长改为按频率档配置（`step3_stratify.stride_periods`），阈值自 2026-11-03
#   起禁止实验级覆盖，所以快筛**不再折叠分层步长**（旧 `L2_STRATIFY_STRIDE=10` 只出现在注释里，
#   实际从未生效，属误导项，已删除）。
# ⚠️ 2026-11-07：同理删除 `L2_SAMPLE_DATES=40`（旧的「共线检测抽样期数 120→40」折叠）。
#   它从未真正生效——共线窗口真身在 `config/equity_selection/multifactor/train.yaml` 的
#   `s4_group_filter.common.window_days`，阈值/窗口一律禁止实验级覆盖；旧值只写在文案里，
#   会让读者以为快筛用了 40 天窗口，属误导项。
L2_MAX_FACTORS = 6
L2_FAST_TAG = "dev 小样本·快筛·不可作结论"

# --------------------------------------------------------------------------- #
# 一、输出小工具
# --------------------------------------------------------------------------- #
def _w(text: str) -> int:
    """终端显示宽度（CJK 记 2 列），用于对齐汇总表。"""
    return sum(2 if ord(c) > 0x2E80 else 1 for c in str(text))


def _pad(text, width: int) -> str:
    text = str(text)
    return text + " " * max(0, width - _w(text))


def _sec(seconds) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m{seconds % 60:04.1f}s"


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, _WS).replace(os.sep, "/")
    except ValueError:
        return path


def _fmt(value, limit: int = 60) -> str:
    """差异摘要里的值格式化（列表压成一行，过长截断）。"""
    if isinstance(value, (list, tuple)):
        text = "[" + ", ".join(_fmt(x) for x in value) + "]"
    elif isinstance(value, dict):
        text = "{" + ", ".join(f"{k}: {_fmt(v)}" for k, v in value.items()) + "}"
    elif value is None:
        text = "null"
    else:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


class _Diffs:
    """派生差异清单（终端摘要用）。"""

    def __init__(self):
        self.rows = []

    def add(self, path: str, old, new):
        if old != new:
            self.rows.append((path, old, new))

    def print(self):
        if not self.rows:
            print("  （派生未改变任何参数）")
            return
        keys = [r[0] for r in self.rows]
        kw = min(max(_w(k) for k in keys), 28)
        for path, old, new in self.rows:
            print(f"  {_pad(path, kw)}  {_fmt(old, 40)}  →  {_fmt(new, 40)}")


class _Filter:
    """stdout 过滤器：默认只放行关键行（阶段标题/结论/警告），其余进环形缓冲，失败时倒出。"""

    KEY = ("[stages]", "[backtest-grid]", "[composite]", "[screen", "[strategy]",
           "[factor-panels]", "[report", "❌", "✅", "⚠️", "Traceback", "Error")

    def __init__(self, verbose: bool):
        self.verbose = verbose
        self._stdout = sys.stdout
        self.tail = ""

    def write(self, s):
        self.tail = (self.tail + s)[-20000:]
        if self.verbose or not s.strip() or any(k in s for k in self.KEY):
            self._stdout.write(s)

    def flush(self):
        self._stdout.flush()

    def isatty(self):
        return False


# --------------------------------------------------------------------------- #
# 二、配置解析与派生
# --------------------------------------------------------------------------- #
def _resolve_config(arg) -> str:
    """`--config` → 绝对路径；缺省用主线配置，找不到时列出可选项。

    自动挑选时**只认 `method: multifactor`**（2026-11-17）：L1/L2 的派生配置与快筛链路是
    按多因子（候选因子池 → 七步筛选）写的，`method: index`（单资产择时）或 `earnings_trend`
    的实验放进 `experiment/` 后会被按选股口径预演 → 报「para.preprocess.candidates 为空」，
    表现为「加了一个择时实验，dev_check 突然红了」。这些线请用各自入口（`train.py --config`）。
    """
    if arg:
        path = arg if os.path.isabs(arg) else os.path.join(_WS, arg)
        if not os.path.exists(path):
            raise SystemExit(f"[dev] 配置文件不存在：{arg}")
        return path
    if os.path.exists(DEFAULT_CONFIG):
        return DEFAULT_CONFIG
    _roots = [os.path.join(_WS, "experiment"), os.path.join(_WS, "experiment", "keep")]
    paths = [os.path.join(root, d, "train.yaml")
             for root in _roots if os.path.isdir(root)
             for d in os.listdir(root)
             if os.path.exists(os.path.join(root, d, "train.yaml"))]
    # keep 是「主题/实验」两级（2026-11-19 起）：`experiment/keep/<主题>/<实验>/train.yaml`
    keep = os.path.join(_WS, "experiment", "keep")
    if os.path.isdir(keep):
        for theme in os.listdir(keep):
            tdir = os.path.join(keep, theme)
            if not os.path.isdir(tdir):
                continue
            paths.extend(os.path.join(tdir, d, "train.yaml") for d in os.listdir(tdir)
                         if os.path.exists(os.path.join(tdir, d, "train.yaml")))
    cands = sorted(p for p in set(paths) if _method_of(p) == "multifactor")
    if not cands:
        raise SystemExit(
            "[dev] 没找到任何 `method: multifactor` 的 experiment/<实验>/train.yaml "
            "或 experiment/keep/<主题>/<实验>/train.yaml，请用 --config 指定")
    print(f"[dev] 缺省配置不存在，改用最近的：{_rel(cands[-1])}")
    return cands[-1]


def _method_of(path) -> str:
    """读 `strategy_equity_selection.method`（读不到返回空串，视为不适用 L1/L2）。"""
    try:
        import yaml

        with open(path, encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
    except Exception:                       # noqa: BLE001  解析失败交给后续正式校验报错
        return ""
    block = payload.get("strategy_equity_selection") or {}
    return str(block.get("method") or "").strip().lower()


def _run_name(cfg: dict, config_path: str) -> str:
    raw = str(cfg.get("name") or os.path.basename(os.path.dirname(config_path)) or "run")
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in raw) or "run"


def _first(value):
    """**标量字段**的列表 → 首值；结构列表（元素是 dict/list）原样返回。

    为什么不能无脑取首值：`timings.params.factors`（`[{factor, factor_params, weight}, …]`）
    与 `params.buckets`（`[{lt: …, pos: …}, {pos: 1.0}]`）是**结构**不是网格维——
    折成第一个 dict 会让多因子合成退化为单因子、多档择时退化为单档（2026-11-07 实测：
    L2 报 `params.factors[0] 必须是映射，收到 str`，因为 dict 被当成序列迭代出了键名）。
    """
    if isinstance(value, (list, tuple)):
        if not value or isinstance(value[0], (dict, list, tuple)):
            return value
        return value[0]
    return value


def _fold_timing(item) -> dict:
    """单个择时档：`params` 里的列表折叠成首值（其余字段原样）。"""
    one = dict(item or {})
    params = one.get("params")
    if isinstance(params, dict):
        one["params"] = {k: _first(v) for k, v in params.items()}
    return one


def _fold_block(block: str, cfg: dict, diffs: _Diffs) -> dict:
    """一个配置块（同质变体）：可调参字段取首值，子块按注册表递归下钻。"""
    out = {}
    for key, value in (cfg or {}).items():
        fs = grid_spec.spec_of(block, key)
        if fs is not None and fs.kind == grid_spec.SCALAR:
            folded = _first(value)
            diffs.add(f"{block}.{key}", value, folded)
            out[key] = folded
            continue
        sub = f"{block}.{key}"
        if isinstance(value, dict) and grid_spec.has_block(sub):   # stop_loss / select 子块
            node = {}
            for sk, sv in value.items():
                sfs = grid_spec.spec_of(sub, sk)
                if sfs is not None and sfs.kind == grid_spec.SCALAR:
                    folded = _first(sv)
                    diffs.add(f"{sub}.{sk}", sv, folded)
                    node[sk] = folded
                else:
                    node[sk] = sv
            out[key] = node
            continue
        out[key] = value
    return out


def _fold_timings(block_cfg: dict, keep_timings: bool, diffs: _Diffs) -> dict:
    """`strategy_timings` 块：`items` 截成 1 档（`--keep-timings` 时保留全部）。"""
    out = dict(block_cfg or {})
    items = list(out.get("items") or [])
    if keep_timings or len(items) <= 1:
        picked = items
    else:
        # 折叠只留 1 档时**优先留第一个 enabled=true 的档**：首档通常是「不择时」对照，
        # 仓位恒 1.0 → 组合收益 = 基准收益 → 超额恒 0 → s6 的 excess IR 算不出。
        picked = [next((t for t in items
                        if isinstance(t, dict) and bool(t.get("enabled"))), items[0])]
    picked = [_fold_timing(t) for t in picked]
    if len(picked) != len(items):
        diffs.add("strategy_timings.items", f"{len(items)} 档", f"{len(picked)} 档（优先留有信号的档）")
    out["items"] = picked
    return out


def _fold_homo(block_cfg: dict, block: str, diffs: _Diffs) -> dict:
    """`backtest` 块（同质变体）：可调参字段取首值，基准对比置空。"""
    out = {}
    for key, value in (block_cfg or {}).items():
        fs = grid_spec.spec_of(block, key)
        if fs is not None and fs.kind == grid_spec.SCALAR:
            folded = _first(value)
            diffs.add(f"{block}.{key}", value, folded)
            out[key] = folded
            continue
        out[key] = value
    bench = out.get("benchmark_pool")
    if bench:                                       # 小样本不出基准对比：省 IO，也少一条告警噪音
        diffs.add("backtest.benchmark_pool", bench, None)
        out["benchmark_pool"] = None
    return out


def _cap_candidates(cands, cap: int, seed: str, diffs: _Diffs) -> list:
    """`strategy.stock_selection.preprocess.candidates` → 确定性抽样（L2 快筛；`cap<=0` 或未超限时原样返回）。

    保留规则（**保证代码路径不被抽样剪掉**）：
      · `small_cap_total_mv`（小市值锚点）必留——2026-11-16 起没有 `seed_factor` 字段，
        但它仍是最常入选的因子，抽样时保留可覆盖「单因子路径」；
      · 每个大类至少留 1 个 base（走日频路径）；
      · 每个大类至少留 1 个原生低频因子（月度宏观 / 季度财报，走混频观测网格路径）；
      · 其余名额按排序后的**等距抽样**补足，不引入随机数（同参数必得同一集合）。
    产物里写的是**显式 id 清单**（不是 `all`）：`factors` 阶段据此只覆盖这些面板。
    """
    cands = list(dict.fromkeys(str(f) for f in cands))
    cap = int(cap or 0)
    if cap <= 0 or len(cands) <= cap:
        return cands
    keep = {seed} if seed and seed in cands else set()
    by_kind, by_kind_low = {}, {}
    for fid in cands:
        k = str(catalog.kind_of(fid))
        by_kind.setdefault(k, []).append(fid)
        if catalog.freq_of(fid) != "daily":
            by_kind_low.setdefault(k, []).append(fid)
    for k in sorted(by_kind):
        keep.add(by_kind[k][0])
    for k in sorted(by_kind_low):
        keep.add(by_kind_low[k][0])
    rest = [f for f in cands if f not in keep]
    if len(keep) < cap and rest:
        need = cap - len(keep)
        step = len(rest) / float(need)
        keep.update(rest[min(int(i * step), len(rest) - 1)] for i in range(need))
    out = [f for f in cands if f in keep]
    diffs.add("strategy.stock_selection.preprocess.candidates",
              f"{len(cands)} 个（{len(by_kind)} 大类）",
              f"{len(out)} 个（快筛抽样：每大类 base + 原生低频各 1，其余等距）")
    return out


def _window_start(orig_start: str, years: float, trade_days):
    """数据末端往前推 `years` 年，对齐到之后第一个交易日；不小于原起点。"""
    end = trade_days[-1]
    anchor = dt.date(int(end[:4]), int(end[4:6]), int(end[6:]))
    target = anchor - dt.timedelta(days=int(round(365.25 * float(years))))
    text = target.strftime("%Y%m%d")
    later = [d for d in trade_days if d >= text]
    if not later:
        raise SystemExit(f"[dev] --years {years} 把窗口推到数据末端之后了（end={end}）")
    start = max(later[0], str(orig_start))
    n_days = len([d for d in trade_days if start <= d <= end])
    if n_days < MIN_TRADE_DAYS:
        raise SystemExit(
            f"[dev] 小样本窗口只有 {n_days} 个交易日（{start}~{end}），少于下限 {MIN_TRADE_DAYS}。\n"
            f"  请调大 --years（当前 {years}）。")
    return start, end, n_days


def derive(config_path: str, dev_dir: str, years: float,
           keep_timings: bool, candidates_cap: int = 0) -> dict:
    """源配置 → 小样本派生配置（写盘 + 返回上下文）。

    `candidates_cap`：候选规模上限（`<=0` = 不缩，与改造前行为一致）。缩候选只在
    L2 快筛里用，见 `_cap_candidates` 的保留规则。
    """
    cfg = load_yaml(config_path)
    diffs = _Diffs()
    trade_days = [str(d) for d in (config_trade_cal() or [])]
    if not trade_days:
        raise SystemExit("[dev] trade_cal 为空，无法派生时间窗口")

    pool_cfg = dict(cfg.get("stock_candidates") or {})
    start, end, n_days = _window_start(pool_cfg.get("start") or "20070104", years, trade_days)

    # 异质块：先按注册表展开取第一组（s1_stock_candidates/s3_single_filter/composite 的网格维一次折掉）
    pool_one = grid_spec.expand_block(pool_cfg, "stock_candidates")[0] if pool_cfg else {}
    # ⚠️ 引用形态（`collection: X`）下 `start` 由该指数 yaml 决定（多为 2010），派生配置写不进去
    # （解析期会按指数口径重建整块，`start` 被顶掉）。因此 L2 的「小样本」不靠缩 start，而靠
    # **折几何**：`train_months` 定小 → 首个折月落得早，只跑该折那几个月（见下面 validation 段）。
    diffs.add("stock_candidates.start", pool_cfg.get("start"), start)
    pool_one["start"] = start
    raw_end = str(pool_one.get("end") or "").strip()
    if len(raw_end) == 8 and raw_end.isdigit() and raw_end < start:
        raise SystemExit(
            f"[dev] 源配置 stock_candidates.end={raw_end} 早于小样本窗口起点 {start}（--years {years}）。\n"
            f"  请调小 --years，或改用 end=now 的配置做开发期体检。")

    # 池不截断（2026-10-31）：小样本只缩时间窗，候选范围恒为板块并集全量；
    # 不要再往派生配置里写 pool.size —— 它不在 `grid_spec` 注册表里，解析期直接报「未知字段」。

    # 方法专属字段在 `strategy_equity_selection.para` 之下；块路径即注册表路径，
    # `expand_block` 按它递归认字段。
    sel_src = dict(cfg.get("strategy_equity_selection") or {})
    para_src = dict(sel_src.get("para") or {})
    para_one = {}
    for sub, sub_cfg in para_src.items():
        if isinstance(sub_cfg, dict):
            para_one[sub] = grid_spec.expand_block(
                dict(sub_cfg), f"strategy_equity_selection.para.{sub}")[0]
        else:
            para_one[sub] = sub_cfg
    sf_one = dict(para_one.get("single_filter") or {})
    gf_one = dict(para_one.get("group_filter") or {})
    # 阈值不再往派生配置里写（2026-11-03：真身只有 config/）：
    # 体检档 `criteria.dev.yaml` 只 `extends` 正式档（**两档阈值逐字段相同**，进程启动时已设
    # QUANT_CONFIG_PROFILE=dev）；小样本「期数/折数不足」由 `strategy_config.is_dev_profile()`
    # 降级为告警放行，**不靠改阈值**。
    # 评估档必须落到日频：3 年窗口只有 ~727 个交易日，月频/季频档能切出的期数（~36/~9）
    # 撑不起正式档的显著度门槛（那是样本量问题，不是阈值问题，且期数下限现已自动推导）。
    _raw_h = sf_one.get("predict_days")
    if _raw_h in (None, "", "auto"):
        sf_one["predict_days"] = 1
        diffs.add("strategy_equity_selection.para.single_filter.predict_days", _raw_h or "auto", 1)

    # ---- L2 快筛折叠（2026-11-01）：只压耗时最贵的一项，登记进 diffs ----
    # ① 增量裁决轮数：源配置可能写 50（跑到「无候选通过」为止，实测 29 轮），
    #    每轮都要重读全部候选 —— L2 只验链路，取前 6 个足够覆盖「入选/停止/截断」三条分支。
    _raw_max = gf_one.get("max_factors")
    _max_f = L2_MAX_FACTORS if _raw_max is None else min(int(_raw_max), L2_MAX_FACTORS)
    diffs.add("strategy_equity_selection.para.group_filter.max_factors", _raw_max, _max_f)
    gf_one["max_factors"] = _max_f
    # ③ 候选规模：`[all]` = 235 个 base 面板（2026-11-05 起；此前 224，再前 229 base + 392 变体 = 621），
    #    抽样保留每个大类的一个 base（混频路径仍被覆盖）。`--candidates-cap 0` = 不缩。
    factors_one = dict(para_one.get("preprocess") or {})
    if int(candidates_cap or 0) > 0:
        _seed = "small_cap_total_mv"
        _cands = presets.resolve_candidates(list(factors_one.get("candidates") or []))
        factors_one["candidates"] = _cap_candidates(_cands, int(candidates_cap), _seed, diffs)
    composite_one = dict(para_one.get("composite") or {})
    schema = composite_one.get("weight_schema")
    if isinstance(schema, (list, tuple)):
        composite_one["weight_schema"] = _first(schema)
        diffs.add("strategy_equity_selection.para.composite.weight_schema", schema,
                  composite_one["weight_schema"])

    # 方法专属字段回填（只覆盖存在的那几个子块；财报/指数的 events、index 等原样透传）
    if "single_filter" in para_one:
        para_one["single_filter"] = sf_one
    if "group_filter" in para_one:
        para_one["group_filter"] = gf_one
    if "preprocess" in para_one:
        para_one["preprocess"] = factors_one
    if "composite" in para_one:
        para_one["composite"] = composite_one

    # 交易字段（method / 公共字段 / stop_loss / select）单独折叠；`para` 走上面的 expand_block
    trade_one = _fold_block("strategy_equity_selection",
                            {k: v for k, v in sel_src.items() if k != "para"}, diffs)
    timing_one = _fold_timings(dict(cfg.get("strategy_timings") or {}), keep_timings, diffs)
    backtest_one = _fold_homo(dict(cfg.get("backtest") or {}), "backtest", diffs)

    # validation（2026-11-16，单位=自然月）：派生配置**必须显式写回**，且折数折成 1 ——
    #   ① 不写回 → 派生配置用缺省 `fold_stride_months: 12`，`count_combos` 会按十几折放大，
    #      L1「单变体单组合」断言必然失败（派生漏字段，不是实验配置错）；
    #   ② 池 start 由指数口径决定（多为 2010-01），所以「小样本」只能靠折几何：把 `train_months`
    #      定在 36（首个折月 = 2010-01 + 36 + test − 1 ≈ 2013 年），步长写 1200 个月（=100 年）
    #      ⇒ 只派生出**一折**；该折只用 2010~2013 的数据（预热 500 天装得进 36 个月训练窗）。
    val_src = dict(cfg.get("validation") or {})
    _split_src = dict(val_src.get("split") or {})
    _split_one = {"train_months": 36,
                  "eval_months": int(_split_src.get("eval_months", 6) or 6)}
    for _k, _v in _split_one.items():
        diffs.add(f"validation.split.{_k}", _split_src.get(_k), _v)
    val_one = {"fold_stride_months": 1200,
               "eval_role": val_src.get("eval_role") or "valid",
               "split": _split_one}
    if val_src.get("beta") is not None:
        val_one["beta"] = val_src["beta"]

    report_cfg = dict(cfg.get("report") or {})
    if report_cfg.get("title"):
        # 标题是唯一会进 `doc/` 与报告头部的口径声明：必须写明是快筛产物，
        # 否则读者会把它当成正式结论引用。
        _title = str(report_cfg["title"])
        _suffix = f"（{L2_FAST_TAG}）"
        # 报告文件名 = `报告_<title>.html`，Linux 单个文件名上限 255 字节（中文 3 字节/字）；
        # 长标题（如择时深度 217 字节）再加上快筛标签会直接 OSError: File name too long，
        # 因此按字节预算截断标题主体（派生配置头部已完整记录源标题，不丢信息）。
        _budget = 240 - len(f"报告_{_suffix}.html".encode("utf-8"))
        _orig = _title
        while _title and len(_title.encode("utf-8")) > _budget:
            _title = _title[:-1]
        if _title != _orig:
            diffs.add("report.title", f"{len(_orig.encode('utf-8'))} 字节（超限）",
                      f"{_title}{_suffix}")
        report_cfg["title"] = f"{_title}{_suffix}"
    if report_cfg.get("strategy_id"):
        report_cfg["strategy_id"] = f"{report_cfg['strategy_id']}_dev"

    name = _run_name(cfg, config_path)
    result_dir = os.path.join(dev_dir, "result")
    diffs.add("out", cfg.get("out"), _rel(result_dir))

    derived = {
        "name": f"{name}_dev",
        "out": result_dir,                      # 绝对路径：与 cwd 无关
        "stock_candidates": pool_one,
        "strategy_equity_selection": {**trade_one, "para": para_one},
        "backtest": backtest_one,
        "validation": val_one,
        "report": report_cfg,
    }
    if cfg.get("strategy_timings") is not None:
        derived["strategy_timings"] = timing_one

    os.makedirs(dev_dir, exist_ok=True)
    yaml_path = os.path.join(dev_dir, "train.yaml")
    header = (
        "# ==========================================================================\n"
        "# 自动生成：scripts/dev_check.py 派生的小样本配置（请勿手改，重跑即覆盖）\n"
        f"# 源配置: {_rel(config_path)}\n"
        f"# 口径: {L2_FAST_TAG} —— 只验证链路可跑通，**不可作因子质量/收益结论**\n"
        f"# 小样本: 窗口 {start}~{end}（{n_days} 交易日）；池 = 板块并集全量（不截断）；"
        f"折 = 1（validation.fold_stride_months 折成 1200、train 36m → 只跑 2013 年那一折）；"
        f"网格折叠为单组合\n"
        f"# 快筛折叠: max_factors≤{L2_MAX_FACTORS} / 候选上限 "
        f"{int(candidates_cap or 0) or '不缩'}\n"
        "# 重新生成: python scripts/dev_check.py --config <源配置> --level 2\n"
        "# ==========================================================================\n\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump(derived, f, allow_unicode=True, sort_keys=False, default_flow_style=False)

    return {
        "name": name,
        "source": config_path,
        "yaml_path": yaml_path,
        "dev_dir": dev_dir,
        "result_dir": result_dir,
        "doc_dir": os.path.join(dev_dir, "doc"),
        "strategy_path": os.path.join(dev_dir, "predict.yaml"),
        "start": start,
        "end": end,
        "n_days": n_days,
        "diffs": diffs,
        "derived": derived,
    }


def config_trade_cal():
    from common.util.io import load_json
    return load_json(config.TRADE_CAL, [])


def _assert_single_config(ctx) -> list:
    """派生后必须是「一份配置 × 1 个回测组合」，否则说明折叠漏了字段。

    `stock_candidates` 与 `strategy_equity_selection.para.*` 方法专属块本身就不允许写数组
    （解析期直接报错），所以这里只校验交易字段 / 择时档 / `backtest` 的同质网格有没有被
    `derive()` 折成单值。
    """
    import types

    errs = []
    spec = load_train_spec(ctx["yaml_path"])
    sel = spec.strategy_equity_selection
    stg = dict(sel.to_dict())
    stg["timings"] = list((spec.strategy_timings.to_dict().get("items") or []))
    combos = count_combos(spec.backtest, types.SimpleNamespace(to_dict=lambda: stg),
                          types.SimpleNamespace(
                              to_dict=lambda: dict((sel.para or {}).get("composite") or {})),
                          spec.validation)
    limit = MAX_TIMINGS_FOLDED if ctx.get("keep_timings") else 1
    if combos > limit:
        why = (f"--keep-timings 下择时档位不得超过 {MAX_TIMINGS_FOLDED} 档，实际会跑 {combos} 组"
               if ctx.get("keep_timings") else "strategy/backtest 还有列表没折成单值")
        errs.append(f"回测组合数 {combos} > 上限 {limit}（{why}）")
    ctx["n_combos"] = combos
    return errs


# --------------------------------------------------------------------------- #
# 三、产物断言
# --------------------------------------------------------------------------- #
def _load_json_file(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _check_json(path, tag, lenient=False):
    if not os.path.exists(path):
        return [] if lenient else [f"缺 {tag}：{_rel(path)}"]
    try:
        data = _load_json_file(path)
    except Exception as e:
        return [f"{tag} 解析失败：{e}（{_rel(path)}）"]
    if not data:
        return [f"{tag} 是空 JSON：{_rel(path)}"]
    return []


def _check_csv(path, tag, min_rows=1, min_cols=1, lenient=False):
    if not os.path.exists(path):
        return [] if lenient else [f"缺 {tag}：{_rel(path)}"]
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return [f"{tag} 解析失败：{e}（{_rel(path)}）"]
    if len(df) < min_rows or df.shape[1] < min_cols:
        return [f"{tag} 空产出：{df.shape[0]} 行 × {df.shape[1]} 列（{_rel(path)}）"]
    return []


def _check_panel(path, tag, lenient=False):
    if not os.path.exists(path):
        return [] if lenient else [f"缺 {tag}：{_rel(path)}"]
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        return [f"{tag} 读盘失败：{e}（{_rel(path)}）"]
    if df.empty or df.shape[1] == 0:
        return [f"{tag} 空面板：{df.shape}（{_rel(path)}）"]
    if df.isna().all().all():
        return [f"{tag} 全 NaN：{df.shape}（{_rel(path)}）"]
    return []


def _is_factor_id(name: str) -> bool:
    """该列名是否是因子 id（宽表 / 因子×因子方阵的列，本来就不翻译）。

    因子库对**未知 id** 抛的是 `common.error.errors.FactorSpecError`（不是 SystemExit），
    所以这里必须同时容错：普通列名（如 `coverage_pct`）不是因子 id，应返回 False
    交给「未中文化字段」判定，而不是让断言阶段整体崩掉（2026-11-07 修）。
    """
    try:
        return bool(sc.freq_of_factor(str(name)))
    except (Exception, SystemExit):     # noqa: BLE001 — 任何「不是因子」都按 False 处理
        return False


def check_field_labels(result_dir: str) -> list:
    """结果表表头必须中文化（`config/field_labels.py` 登记的字段）。

    只扫 `artifacts.ARTIFACT_FILE` 登记的逻辑产物（含按频率分片），**宽表跳过列检查**
    （`ic_series.csv` 的列是因子 id）；因子×因子方阵的列同样是因子 id，按注册表判定后豁免。
    表头里出现登记过的**英文**字段、或出现完全未登记的新列，都报出来——前者说明落盘
    绕过了 `result_tables` 统一写盘，后者说明字段忘了进字典。
    """
    errs = []
    for name in art.ARTIFACT_FILE:
        if not name.endswith(".csv") or rt.is_wide(name):
            continue
        for p in rt.paths_of(result_dir, name):
            if not os.path.exists(p):        # 可选产物（如 select_sensitivity）本就没跑
                continue
            try:
                with open(p, encoding="utf-8-sig") as fh:
                    head = next(csv.reader(fh), [])
            except Exception as e:                       # noqa: BLE001
                errs.append(f"{os.path.basename(p)} 表头读取失败：{e}")
                continue
            if not head:
                continue
            unmapped = [c for c in head
                        if c and c not in fl.CN2EN and not _is_factor_id(c)]
            if unmapped:
                errs.append(
                    f"{os.path.basename(p)} 表头有未中文化字段 {unmapped[:6]}"
                    "（落盘须走 result_tables.write_table / write_csv_file，"
                    "并在 config/field_labels.py 登记）")
    return errs


def check_artifacts(result_dir: str, doc_dir: str, strategy_path: str,
                    lenient: bool = False) -> list:
    """L2/L3 共用的关键产物断言：存在 + 可解析 + 非全空。

    `lenient=True`：**只跳过「文件不存在」这一类断言**（`--only` / `--from-stage`
    只跑部分阶段时，没跑到的阶段当然没有新产物）。文件存在时仍按原口径校验
    ——空产出 / 解析失败 / 契约缺字段照样报错。
    """
    errs = []
    if not os.path.isdir(result_dir):
        return [] if lenient else [f"结果目录不存在：{_rel(result_dir)}"]

    # IC 序列按频率分片（`3_3_ic_series_weekly.csv` 等）：至少一份存在且非空即算通过，
    # 逐份都校验（每份都是「日期 × 该频率因子」的宽表）。
    _ic_paths = rt.paths_of(result_dir, "ic_series.csv")
    if _ic_paths:
        for _p in _ic_paths:
            errs += _check_csv(_p, f"IC 序列 {os.path.basename(_p)}",
                               min_rows=1, min_cols=2, lenient=lenient)
    elif not lenient:
        errs.append("IC 序列分片一份都没有（应位于 "
                    f"{rt.paths_of(result_dir, 'ic_series.csv', only_existing=False)[0]} 等）")
    # 四步筛选的证据链是「至少一份」关系：某一步无因子可算时 screen 提前返回，
    # 只写已执行步骤的报告（缺产物时报告直接报错，不空渲染）。ic 报告恒写，必须存在。
    errs += _check_json(art.path(result_dir, "screen_ic_report.json"),
                        "screen_ic_report.json", lenient=lenient)
    others = [f for f in SCREEN_REPORTS if f != "screen_ic_report.json"]
    present = [f for f in others if os.path.exists(art.path(result_dir, f))]
    if not present and not lenient:
        errs.append("四步筛选报告一份都没有（" + "、".join(others) + "）")
    for fn in present:
        errs += _check_json(art.path(result_dir, fn), fn, lenient=lenient)

    comp_path = art.path(result_dir, "composite_report.json")
    errs += _check_json(comp_path, "composite_report.json", lenient=lenient)
    schema = None
    if os.path.exists(comp_path):
        try:
            comp = _load_json_file(comp_path)
            if int(comp.get("n_factors") or 0) < 1:
                errs.append("composite_report.json 的 n_factors < 1（入选因子为空）")
            if not comp.get("selected"):
                errs.append("composite_report.json 的 selected 为空")
            schema = comp.get("chosen_weight_schema")
        except Exception:
            pass                                  # 解析失败已在 _check_json 记过
    if schema:
        errs += _check_panel(art.composite_panel(result_dir, schema),
                             f"合成面板 composite_{schema}.parquet", lenient=lenient)
    _w_paths = rt.paths_of(result_dir, "composite_weights.csv")
    if _w_paths:
        for _p in _w_paths:
            errs += _check_csv(_p, f"合成权重 {os.path.basename(_p)}", lenient=lenient)
    elif not lenient:
        errs.append("合成权重分片一份都没有（composite_weights_*）")

    bt_path = art.path(result_dir, "backtest_microcap.json")
    errs += _check_json(bt_path, "backtest_microcap.json", lenient=lenient)
    if os.path.exists(bt_path):
        try:
            bt = _load_json_file(bt_path)
            best = bt.get("best") or {}
            if int(bt.get("n_combos") or 0) < 1:
                errs.append("backtest_microcap.json 的 n_combos < 1（回测一组都没跑）")
            if not best:
                errs.append("backtest_microcap.json 的 best 为空（没有定稿组合）")
            elif best.get("annual_return") is None:
                errs.append("定稿组合的 annual_return 为 None（回测净值异常）")
        except Exception:
            pass
    # ---- 第 4 阶段前三步产物契约（因子值相关 / 因子 IC 相关 / 共线检测）----
    _value_corr_path = art.path(result_dir, "screen_factor_value_corr_report.json")
    if os.path.exists(_value_corr_path):
        try:
            _value_rep = _load_json_file(_value_corr_path)
            if not isinstance(_value_rep.get("factor_value_corr"), dict):
                errs.append("screen_factor_value_corr_report.json 缺 factor_value_corr 块"
                            "（旧产物？重跑 screen 阶段）")
        except Exception:
            pass                                  # 解析失败已在 _check_json 记过
    _ic_corr_path = art.path(result_dir, "screen_ic_corr_report.json")
    if os.path.exists(_ic_corr_path):
        try:
            _ic_rep = _load_json_file(_ic_corr_path)
            _ic_block = _ic_rep.get("ic_corr")
            if not isinstance(_ic_block, dict):
                errs.append("screen_ic_corr_report.json 缺 ic_corr 块"
                            "（旧产物？重跑 screen 阶段）")
            elif "n_evaluated" not in _ic_block:
                errs.append("ic_corr 块缺 n_evaluated（跨频率对齐后实际入矩阵的因子数）")
        except Exception:
            pass                                  # 解析失败已在 _check_json 记过
    collin_path = art.path(result_dir, "screen_collinearity_report.json")
    if os.path.exists(collin_path):
        try:
            collin = _load_json_file(collin_path)
            block = collin.get("collinearity")
            if not isinstance(block, dict):
                errs.append("screen_collinearity_report.json 缺 collinearity 块"
                            "（旧产物请重跑 screen）")
            else:
                for f in (block.get("factors") or []):
                    if "vif" not in f:
                        errs.append("collinearity.factors 每项必须有 vif 键")
                        break
        except Exception:
            pass                                  # 解析失败已在 _check_json 记过
    for fn, cols in (("screen_factor_value_corr_detail.csv",
                      ("role", "corr", "staged_drop")),
                     ("screen_ic_corr_detail.csv",
                      ("role", "corr", "staged_drop")),
                     ("screen_collinearity_screened.csv",
                      ("vif", "staged_drop", "corr")),
                     ("screen_fama_macbeth_filter_steps.csv", ("lambda_nw_t", "resid_ratio",
                                                       "kept"))):
        path = art.path(result_dir, fn)
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8-sig") as fh:
                head = next(csv.reader(fh), [])
            # 2026-11-03 起表头落盘即中文：期望列名先过一遍 `field_labels`，
            # 同时接受英文（未迁移的旧结果目录）——这里查的是「缺列」，与语言无关。
            missing = [c for c in cols
                       if c not in head and fl.zh(c) not in head]
            if missing:
                errs.append(f"{fn} 缺列 {missing}（旧产物？重跑 screen 阶段）")
        except Exception as e:
            errs.append(f"{fn} 表头读取失败：{e}")

    errs += check_field_labels(result_dir)

    # 回测产物（2026-11-15 起只有滚动折：`wfo/` 汇总 + 口径卡；原一次性 `scan_grid.csv` 已下线）
    _wfo = art.wfo_dir(result_dir)
    errs += _check_csv(os.path.join(_wfo, "folds_all.csv"), "折外汇总 folds_all.csv",
                       lenient=lenient)
    errs += _check_csv(os.path.join(_wfo, "summary.csv"), "样本外汇总 summary.csv",
                       lenient=lenient)

    if not os.path.exists(strategy_path):
        if not lenient:
            errs.append(f"缺 predict.yaml：{_rel(strategy_path)}")
    else:
        try:
            from equity_selection.multifactor.config.strategy_schema import load_strategy

            stg = load_strategy(strategy_path)
            if not stg.factors:
                errs.append("predict.yaml 里 composite.factors 为空（没有交付任何因子）")
            if not stg.selection.get("n_holdings"):
                errs.append("predict.yaml 里 strategy.n_holdings 缺失")
        except Exception as e:
            errs.append(f"predict.yaml 解析失败：{e}")

    if not os.path.isdir(doc_dir):
        if not lenient:
            errs.append(f"缺报告目录：{_rel(doc_dir)}")
    else:
        names = os.listdir(doc_dir)
        # 2026-11-02 起报告只产 HTML（rendering.html 统一渲染、图表内嵌 lightweight-charts），
        # 不再要求 `.md`；旧目录里残留的 .md 属于历史产物。
        if not any(n.endswith(".html") for n in names):
            errs.append(f"报告目录没有 .html：{_rel(doc_dir)}")
    return errs


# --------------------------------------------------------------------------- #
# 四、各级执行
# --------------------------------------------------------------------------- #
def _short_tail(text: str, lines: int = 25) -> str:
    rows = [r for r in (text or "").splitlines() if r.strip()]
    return "\n".join("    " + r for r in rows[-lines:])


def run_level0(verbose: bool):
    """L0：静态体检 = scripts/smoke.py（16 项，纯离线）。"""
    t0 = time.time()
    cmd = [PY, os.path.join(_HERE, "smoke.py")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return False, time.time() - t0, ["smoke 超时（>900s）"], {}
    out = (r.stdout or "") + (r.stderr or "")
    if verbose:
        print(out)
    if r.returncode == 0:
        last = [x for x in out.splitlines() if x.strip()][-1:]
        print(f"  smoke：{last[0] if last else '通过'}")
        return True, time.time() - t0, [], {}
    errs = ["smoke 未通过："] + _short_tail(out).splitlines()
    return False, time.time() - t0, errs, {}


def run_level1(ctx, verbose: bool):
    """L1：契约预演（纯读盘，秒级）——派生配置合法 + 单变体单组合 + 池名单 + 因子面板。"""
    t0 = time.time()
    errs, notes = [], []
    try:
        spec = load_train_spec(ctx["yaml_path"])
        load_inputs(ctx["yaml_path"])            # 解析一遍：字段/池/网格校验都在这里
        print(f"  派生配置合法：{len(STEPS)} 个阶段（s1~s8 顺序固定，无阶段开关）")
    except SystemExit as e:
        return False, time.time() - t0, [f"派生配置校验失败：{e}"], {}
    except Exception as e:
        return False, time.time() - t0, [f"派生配置校验异常：{e}"], {}

    single = _assert_single_config(ctx)
    errs += single
    if not single:
        print(f"  单份配置：回测 {ctx['n_combos']} 组（同质网格）")

    # 池名单抽样：窗口最后一个交易日解析一次（含 t-1 市值排序、ST/次新过滤）
    # 抽样日 = min(小样本窗口末日, 源配置 pool.end)：源配置写了显式 end（如 `20261026`）而
    # trade_cal 已到更晚（`20261029`）时，末尾几日的**市值还没落盘** → 池为空，会把「数据未更新」
    # 误报成「配置有问题」（`全因子库筛选_含小市值`、`PPI敏感度验证` 两个实验都踩过）。
    try:
        pool_spec = parse_pool_spec(dict(spec.stock_candidates), ctx["yaml_path"])
        # 池口径显式性守卫（2026-11-02）：`stock_candidates.filters` 缺键 = 吃「A 股默认池（小市值低流动
        # 指数）」的缺省；缺省本身合法，但要把口径打印出来——否则「池悄悄换了」没人发现。
        declared = dict(spec.stock_candidates or {})
        implicit = [k for k in ("boards", "exclude_st", "exclude_new_days", "filters")
                    if k not in declared]
        cond = "；".join(pools_mod.filter_report(pool_spec.filters)) or "无门槛（只按板块并集）"
        if implicit:
            print(f"  ⚠️ stock_candidates 块未显式声明 {implicit} → 采用缺省："
                  f"{pools_mod.pool_label(pool_spec)}（{cond}）")
        else:
            print(f"  池口径显式声明：{pools_mod.pool_label(pool_spec)}（{cond}）")
        day = str(ctx["end"])
        raw_end = str((ctx.get("derived", {}).get("stock_candidates") or {}).get("end") or "").strip()
        if len(raw_end) == 8 and raw_end.isdigit() and raw_end < day:
            day = raw_end
        sampled = EquityCandidates().members(pool_spec, days=[day]).by_day
        codes = sampled.get(day) or []
        if not codes:
            errs.append(f"池名单为空（{day}，boards={pool_spec.boards}）")
        else:
            print(f"  池名单抽样：{day} 有 {len(codes)} 只"
                  f"（boards={'+'.join(pool_spec.boards)}，板块并集不截断）")
    except SystemExit as e:
        errs.append(f"池解析失败：{e}")
    except Exception as e:
        errs.append(f"池解析异常：{e}")

    # 候选因子面板：缺的会在 L2 的 factors 阶段现建，这里只提示不判失败
    try:
        _pre = dict((spec.strategy_equity_selection.para or {}).get("preprocess") or {})
        cands = presets.resolve_candidates(dict(_pre).get("candidates") or [])
        missing = [f for f in cands if not os.path.exists(presets.factor_path(f))]
        if not cands:
            errs.append("strategy_equity_selection.para.preprocess.candidates 展开后为空（L2 无因子可筛）")
        elif missing:
            notes.append(f"缺 {len(missing)} 个因子面板（{missing[:5]}），"
                         "L2 的 factors 阶段会先构建，首次会慢一些")
        else:
            print(f"  候选因子面板齐备：{len(cands)} 个")
        if not os.path.exists(presets.RET_PANEL_PATH):
            errs.append(f"缺收益面板 ret_panel.parquet（{_rel(presets.RET_PANEL_PATH)}）")
    except SystemExit as e:
        errs.append(f"因子面板检查失败：{e}")
    except Exception as e:
        errs.append(f"因子面板检查异常：{e}")

    for n in notes:
        print(f"  ⚠️  {n}")
    return not errs, time.time() - t0, errs, {}


def _run_steps(yaml_path: str, result_dir: str, verbose: bool,
               only=None, start=None):
    """跑 L2 的执行段：`only`（单步）/ `start`（从某步到尾）/ 都不给（全链路）。"""
    filt = _Filter(verbose)
    real_stdout = sys.stdout
    t0 = time.time()
    picked = []
    try:
        sys.stdout = filt
        try:
            picked = execute_steps(load_inputs(yaml_path, out=result_dir),
                                   only=only, start=start)["stages"]
        except SystemExit as e:
            return False, f"执行失败：{e}", filt.tail, picked
        except Exception as e:
            return (False, f"执行异常：{e}\n{traceback.format_exc(limit=3)}",
                    filt.tail, picked)
    finally:
        sys.stdout = real_stdout
    real_stdout.write(f"  ✅ 执行 {len(picked)} 段 {' → '.join(picked)} "
                      f"（{_sec(time.time() - t0)}）\n")
    real_stdout.flush()
    return True, "", "", picked


def run_level2(ctx, verbose: bool):
    """L2：小样本链路，产物落 experiment/_dev/<名>/。

    `ctx["only"]` / `ctx["start"]` 来自路由（`--only` / `--from-stage` / `--auto`）：
    只跑部分阶段时，未执行阶段的产物断言降级为 `lenient`（只跳过「文件不存在」，
    文件存在时仍按原口径校验非空与契约）。
    """
    t0 = time.time()
    stage_times = {}
    only, start = ctx.get("only"), ctx.get("start")
    # 注：`stacked_corr`（整表堆叠 Spearman，121 因子约 95s）已于 2026-11-08 整体删除，
    # 这里不再需要任何「开发期快筛关掉它」的开关。
    ok, err, tail, picked = _run_steps(ctx["yaml_path"], ctx["result_dir"], verbose,
                                       only=only, start=start)
    if not ok:
        return False, time.time() - t0, [err] + _short_tail(tail).splitlines(), stage_times
    partial = bool(only or start)
    errs = check_artifacts(ctx["result_dir"], ctx["doc_dir"], ctx["strategy_path"],
                           lenient=partial)
    return not errs, time.time() - t0, errs, stage_times


def run_level3(ctx, verbose: bool):
    """L3：原配置全量（含建池重建 + 全部回测组合），产物落 _dev/<名>/full/ 不覆盖正式结果。"""
    t0 = time.time()
    full_dir = os.path.join(ctx["dev_dir"], "full")
    result_dir = os.path.join(full_dir, "result")
    stage_times = {}
    filt = _Filter(verbose)
    real_stdout = sys.stdout
    try:
        sys.stdout = filt
        try:
            execute_steps(load_inputs(ctx["source"], out=result_dir))
        except SystemExit as e:
            return False, time.time() - t0, [f"全量跑失败：{e}"] + _short_tail(filt.tail).splitlines(), {}
        except Exception as e:
            return (False, time.time() - t0,
                    [f"全量跑异常：{e}\n{traceback.format_exc(limit=3)}"], {})
    finally:
        sys.stdout = real_stdout
    errs = check_artifacts(result_dir, os.path.join(full_dir, "doc"),
                           os.path.join(full_dir, "predict.yaml"))
    return not errs, time.time() - t0, errs, stage_times


# --------------------------------------------------------------------------- #
# 五、耗时基线
# --------------------------------------------------------------------------- #
def _hist_path(dev_dir: str) -> str:
    return os.path.join(dev_dir, "dev_check.json")


def _load_hist(dev_dir: str) -> list:
    path = _hist_path(dev_dir)
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return list(data.get("history") or [])
    except Exception:
        return []


def _save_hist(dev_dir: str, entry: dict):
    hist = _load_hist(dev_dir) + [entry]
    payload = {"updated": entry["ts"], "source": entry.get("source"),
               "history": hist[-HIST_KEEP:]}
    path = _hist_path(dev_dir)
    # `experiment/_dev/` 会被清空（2026-11-01 用户清理），L0 不产出小样本目录，
    # 所以落盘前必须自己建目录，否则 L0 每次都崩在 FileNotFoundError。
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _prev_same_level(hist: list, level: int):
    for entry in reversed(hist):
        if int(entry.get("level", -1)) == level:
            return entry
    return None


# --------------------------------------------------------------------------- #
# 六、主流程
# --------------------------------------------------------------------------- #
LEVEL_TITLE = {
    0: "L0 静态体检（smoke 16 项：语法/import/锚点/台账/模板/零脚本/池时效/缓存/scripts 白名单/research 边界/因子目录/src 禁 CLI）",
    1: "L1 契约预演（派生配置合法 / 单变体单组合 / 池名单抽样 / 因子面板）",
    2: "L2 小样本快筛全链路（缩窗口+折网格+快筛折叠，产物落 experiment/_dev/）",
    3: "L3 全量（原配置原样跑）",
}
LEVEL_SHORT = {
    0: "静态体检（smoke 16 项）",
    1: "契约预演（派生/单组合/池/面板）",
    2: "小样本快筛全链路（dev 派生配置）",
    3: "全量（原配置）",
}


# --------------------------------------------------------------------------- #
# 六、按改动落点路由（2026-11-13）：改到哪一段就只跑哪一段
# --------------------------------------------------------------------------- #
#: 改动落点 → 最小重跑阶段（`None` = 影响面横跨多段，按全跑处理）。
#: 匹配是**目录前缀**、**顺序敏感**（先具体后笼统），命中第一条即停。
#: 语义：阶段 k 的代码变了，k 及其下游都必须重算（下游吃的是上游**落盘产物**）；
#: k 之前的上游没变 → 沿用上次产物，不重算。所以「路由 = 取命中的最小阶段、跑到末尾」。
ROUTE_RULES: tuple[tuple[str, "str | None"], ...] = (
    # —— 只影响单段 ——
    ("src/equity_selection/multifactor/s2_preprocess/", "s2_preprocess"),
    ("src/equity_selection/multifactor/factors/", "s2_preprocess"),      # 公式/面板/注册表
    ("src/equity_selection/multifactor/s3_single_filter/", "s3_single_filter"),
    ("src/common/factor_operator/", "s3_single_filter"),                 # 筛选算子（与择时共用）
    ("src/equity_selection/multifactor/s4_group_filter/", "s4_group_filter"),
    ("src/equity_selection/multifactor/s5_composite/", "s5_composite"),
    ("src/equity_selection/multifactor/s6_backtest/", "s6_backtest"),
    ("src/validation/", "s6_backtest"),                                  # 回测引擎 / 成本 / 划分
    ("src/timings/", "s6_backtest"),                                     # 择时只在回测段被调
    ("src/equity_selection/multifactor/s7_report/", "s7_report"),
    ("src/rendering/", "s7_report"),
    # —— 口径 / 配置装载 / 数据 / 股票集合 / 基准：横跨多段，全跑 ——
    ("src/", None),
)

#: 非 `src/` 改动的档位建议（`config/` 是阈值，改它不改链路，只要契约预演）
ROUTE_CONFIG_PREFIX = "config/"
#: 只改动这些 → 只跑 L0（纯文档/工具/测试，不碰任何运行期代码）
ROUTE_L0_PREFIXES = ("docs/", "scripts/", "test/", "research/", ".codebuddy/",
                     "experiment/", "predict/", "log/", "data/")


def changed_files() -> list:
    """本工作区未提交改动（含未跟踪）→ 相对仓库根的 POSIX 路径（失败返回空列表）。"""
    try:
        out = subprocess.run(["git", "-C", _WS, "status", "--porcelain", "-uall"],
                             capture_output=True, text=True, timeout=30)
    except Exception:                       # noqa: BLE001 — 没有 git 就退回全跑
        return []
    if out.returncode != 0:
        return []
    files = []
    for line in out.stdout.splitlines():
        if len(line) < 4:
            continue
        rest = line[3:]
        if " -> " in rest:                  # 重命名：取新路径
            rest = rest.split(" -> ", 1)[1]
        rest = rest.strip().strip('"')
        if rest:
            files.append(rest.replace(os.sep, "/"))
    return files


def route(changed) -> dict:
    """改动文件 → `{level, only, start, why}`（理由串直接打到终端，不许静默路由）。"""
    files = [f for f in (changed or []) if f]
    if not files:
        return {"level": 2, "only": None, "start": None,
                "why": "未检测到未提交改动（或不在 git 仓库内），按全链路处理"}

    stages, full, non_src = [], [], []
    for f in files:
        hit = next((s for p, s in ROUTE_RULES if f.startswith(p)), "非 src")
        if hit == "非 src":
            non_src.append(f)
        elif hit is None:
            full.append(f)
        else:
            stages.append((f, hit))

    if full:
        return {"level": 2, "only": None, "start": None,
                "why": f"{full[0]} 等 {len(full)} 个文件在口径/配置/数据层，影响面横跨多段"}
    if stages:
        # 取**命中的最小阶段**，从它跑到末尾（上游不变 = 沿用产物）
        idx = min(STAGES.index(s) for _f, s in stages)
        first = STAGES[idx]
        n = len(stages) + len(full)
        why = f"{stages[0][0]} 等 {n} 个文件命中 {first}"
        return {"level": 2, "only": None,
                "start": None if idx == 0 else first, "why": why}
    if any(f.startswith(ROUTE_CONFIG_PREFIX) for f in non_src):
        return {"level": 1, "only": None, "start": None,
                "why": f"只改了 {ROUTE_CONFIG_PREFIX}（阈值/参数），链路不变，只需契约预演"}
    l0 = [f for f in non_src if f.startswith(ROUTE_L0_PREFIXES)]
    if l0 and len(l0) == len(non_src):
        return {"level": 0, "only": None, "start": None,
                "why": f"只改了文档/工具/测试（{len(non_src)} 个文件），不碰运行期代码"}
    return {"level": 2, "only": None, "start": None,
            "why": f"改动落点无法归类（{non_src[:1]}），按全链路处理"}


def resolve_plan(args) -> dict:
    """命令行的显式选择优先于自动路由。"""
    if args.only or args.from_stage:
        raw = args.only or args.from_stage
        stage = resolve_step(raw)           # 非法名由 resolve_step 给出可选项并退出
        return {"level": 2,
                "only": stage if args.only else None,
                "start": None if args.only else stage,
                "why": f"命令行显式 {'--only' if args.only else '--from-stage'} {stage}"}
    if not args.auto:
        return {"level": 2, "only": None, "start": None, "why": "--full：显式要求全跑"}
    return route(changed_files())


def print_plan(plan: dict, level: int) -> None:
    """把路由结论打到终端（跑了哪些 / 跳了哪些，避免误以为全跑过）。"""
    if level == 0:
        print(f"[dev] 路由：{plan['why']} → 只跑 L0（静态体检）")
        return
    if level == 1:
        print(f"[dev] 路由：{plan['why']} → 跑到 L1（契约预演）")
        return
    if level == 3:
        print(f"[dev] 路由：{plan['why']} → L3 原配置全量")
        return
    if plan["only"]:
        print(f"[dev] 路由：{plan['why']} → 只跑 {plan['only']}；其余阶段沿用上次产物")
        return
    if plan["start"]:
        idx = STAGES.index(plan["start"])
        skipped = STAGES[:idx]
        print(f"[dev] 路由：{plan['why']} → 执行 {' → '.join(STAGES[idx:])}"
              f"；跳过 {'、'.join(skipped)}（沿用上次产物）")
        return
    print(f"[dev] 路由：{plan['why']} → 全链路 {len(STAGES)} 段")


def main():
    ap = argparse.ArgumentParser(
        description="开发期梯级体检：L0 静态 → L1 契约 → L2 小样本全链路 → L3 全量")
    ap.add_argument("--config", default=None,
                    help="源 train.yaml（缺省 experiment/keep/全因子库筛选_含小市值/train.yaml）")
    ap.add_argument("--level", type=int, default=None, choices=[0, 1, 2, 3],
                    help="跑到该级（含更低级）。0=静态 1=契约 2=小样本 3=全量；"
                         "不给 = 按改动落点自动定（见 --auto/--full）")
    ap.add_argument("--only", default=None, metavar="STAGE",
                    help="L2 只跑该阶段（s1~s7 / s3 / 3 三种写法），其余阶段沿用上次产物")
    ap.add_argument("--from-stage", default=None, metavar="STAGE",
                    help="L2 从该阶段跑到 s7_report（改回测/报告时用）")
    ap.add_argument("--auto", dest="auto", action="store_true", default=True,
                    help="按 git 改动落点自动选阶段（默认开启）")
    ap.add_argument("--full", dest="auto", action="store_false",
                    help="关闭自动路由：L2 跑完整 7 段")
    ap.add_argument("--years", type=float, default=6.0,
                    help="小样本回测窗口长度（年，默认 6；2026-11-07 起按因子自动推导预热窗口，"
                         "最长 500 天，3 年窗口切 7:3 后训练段只有 ~287 天装不下）")
    ap.add_argument("--keep-timings", action="store_true",
                    help="保留全部择时档位（默认只留首档；改择时代码时用）")
    ap.add_argument("--candidates-cap", type=int, default=0,
                    help="L2 候选因子数上限（默认 0 = 不缩；缩时保 seed + 每大类 base/变体各 1，"
                         "结果标「快筛·不可作结论」）")
    ap.add_argument("--clean", action="store_true", help="先清空 experiment/_dev/<名>/")
    ap.add_argument("--verbose", action="store_true", help="透传子进程与链路的全部输出")
    ap.add_argument("--json", action="store_true", help="额外落一份机器可读结果 json")
    args = ap.parse_args()

    plan = resolve_plan(args)
    level = args.level if args.level is not None else plan["level"]
    if (plan["only"] or plan["start"]) and level < 2:
        print(f"[dev] --only/--from-stage 只在 L2 生效：把 --level 从 {level} 抬到 2")
        level = 2
    if level == 3:
        print("[dev] L3 = 原配置全量跑，预计 15~20 分钟；只想验证改动请用默认 --level 2")
        if plan["only"] or plan["start"]:
            print("[dev] L3 忽略 --only/--from-stage 与自动路由（原配置原样跑）")
        plan = {"level": 3, "only": None, "start": None, "why": "--level 3：原配置全量"}
    print_plan(plan, level)

    config_path = _resolve_config(args.config)
    cfg = load_yaml(config_path)
    name = _run_name(cfg, config_path)
    dev_dir = os.path.join(DEV_ROOT, name)
    if args.clean and os.path.isdir(dev_dir):
        shutil.rmtree(dev_dir)
        print(f"[dev] 已清空 {_rel(dev_dir)}")

    ctx = {"name": name, "source": config_path, "dev_dir": dev_dir,
           "keep_timings": args.keep_timings,
           "only": plan["only"], "start": plan["start"]}
    if level >= 1:
        ctx = derive(config_path, dev_dir, args.years, args.keep_timings, args.candidates_cap)
        ctx["keep_timings"] = args.keep_timings
        ctx["only"], ctx["start"] = plan["only"], plan["start"]
        print(f"\n[dev] 源配置：{_rel(config_path)}")
        print(f"[dev] 派生配置：{_rel(ctx['yaml_path'])}")
        print(f"[dev] 小样本：{ctx['start']}~{ctx['end']}（{ctx['n_days']} 交易日）"
              f"/ 池 = 板块并集全量")
        print(f"[dev] 口径：{L2_FAST_TAG}（快筛折叠只压耗时，不构成任何因子质量结论）")
        print("[dev] 派生差异（原值 → 派生值）：")
        ctx["diffs"].print()

    hist = _load_hist(dev_dir)
    started = time.time()
    summary = []          # [(level, title, ok, seconds, prev_seconds)]
    stage_report = {}
    failed = False

    max_level = level
    for level in range(0, max_level + 1):
        print(f"\n{'=' * 78}\n[dev] {LEVEL_TITLE[level]}\n{'=' * 78}")
        if level == 0:
            ok, sec, errs, stages = run_level0(args.verbose)
        elif level == 1:
            ok, sec, errs, stages = run_level1(ctx, args.verbose)
        elif level == 2:
            ok, sec, errs, stages = run_level2(ctx, args.verbose)
        else:
            ok, sec, errs, stages = run_level3(ctx, args.verbose)
        stage_report[level] = stages
        prev = _prev_same_level(hist, level)
        prev_sec = float(prev["seconds"]) if prev and prev.get("seconds") else None
        summary.append((level, LEVEL_SHORT[level], ok, sec, prev_sec))
        _save_hist(dev_dir, {"level": level, "ok": ok, "seconds": round(sec, 2),
                             "ts": dt.datetime.now().isoformat(timespec="seconds"),
                             "source": _rel(config_path), "stages": stages})
        if prev_sec and sec > prev_sec * SLOW_RATIO:
            print(f"  ⚠️  比上次同档慢 {sec / prev_sec:.2f} 倍"
                  f"（上次 {_sec(prev_sec)}）——机器负载波动可忽略，持续变慢要查")
        if not ok:
            failed = True
            print(f"\n❌ {LEVEL_TITLE[level]} 未通过（{_sec(sec)}）：")
            for e in errs[:25]:
                print(f"    - {e}")
            if len(errs) > 25:
                print(f"    ... 另有 {len(errs) - 25} 处")
            hint = {
                0: "修完再跑 --level 0；这一步不过，后面各级都不用跑。",
                1: "派生配置/池/因子面板有问题：先看上面的差异摘要与报错字段。",
                2: f"看 {_rel(dev_dir)} 下的产物定位失败阶段；只重跑某步可 "
                   f"python test/stages.py "
                   f"{_rel(ctx['yaml_path']) if ctx.get('yaml_path') else '<实验>/train.yaml'} "
                   f"s3（s1~s8 任选）",
                3: "全量档失败：先用 --level 2 复现小样本，确认是否与规模相关。",
            }[level]
            print(f"  下一步：{hint}")
            break
        print(f"\n✅ {LEVEL_TITLE[level]} 通过（{_sec(sec)}）")

    total = time.time() - started
    print("\n" + "=" * 78)
    print(_pad("级别", 6) + _pad("项目", 46) + _pad("状态", 8)
          + _pad("本次", 10) + _pad("上次", 10) + "对比")
    print("-" * 78)
    for level, title, ok, sec, prev_sec in summary:
        ratio = f"{sec / prev_sec:.2f}x" if prev_sec else "—"
        print(_pad(f"L{level}", 6) + _pad(title, 46) + _pad("✅ 通过" if ok else "❌ 失败", 8)
              + _pad(_sec(sec), 10) + _pad(_sec(prev_sec), 10) + ratio)
    print("-" * 78)
    reached = summary[-1][0] if summary else -1
    print(f"结论：{'❌ 有失败项（见上）' if failed else f'✅ 跑到 L{reached} 全部通过'}；"
          f"总耗时 {_sec(total)}")
    if not failed and reached < 3:
        print("提示：开发期停在 L2（小样本快筛，耗时看上面各行）即可；收口/提交前仍要跑 "
              "python scripts/smoke.py，需要真实规模结论时加 --level 3。")
        print("      想压耗时：默认已按改动落点只跑受影响阶段（--auto）；"
              "再压可用 --candidates-cap N / --only <阶段>。")
    if max_level >= 1:
        print(f"产物：{_rel(dev_dir)}/（派生配置 train.yaml / result/ / doc/ / predict.yaml）")

    if args.json:
        out_json = os.path.join(dev_dir, "dev_check_result.json")
        os.makedirs(dev_dir, exist_ok=True)
        # 筛选分步耗时（`screen_*_report.json` 的 `timings` 键）：用于前后对比「钱花在哪」，
        # 缺失（没跑 screen / 旧产物）时留空 dict。
        screen_timings, screen_cands = {}, None
        if max_level >= 1 and ctx.get("result_dir"):
            try:
                _p = art.path(ctx["result_dir"], "screen_stratify_report.json")
                if os.path.exists(_p):
                    screen_timings = _load_json_file(_p).get("timings") or {}
                _icp = art.path(ctx["result_dir"], "screen_ic_report.json")
                if os.path.exists(_icp):
                    screen_cands = _load_json_file(_icp).get("n_factors")
            except Exception:
                screen_timings = {}
        payload = {
            "config": _rel(config_path), "level": max_level, "passed": not failed,
            "total_seconds": round(total, 2),
            "route": {"why": plan["why"], "only": plan["only"], "start": plan["start"]},
            "fast_screen": {"tag": L2_FAST_TAG, "candidates_cap": int(args.candidates_cap or 0),
                            "n_candidates": screen_cands,
                            "max_factors": L2_MAX_FACTORS},
            "derived": {k: ctx.get(k) for k in ("yaml_path", "result_dir", "start", "end",
                                                "n_days")} if max_level >= 1 else {},
            "levels": [{"level": lv, "ok": ok, "seconds": round(sec, 2)}
                       for lv, _t, ok, sec, _p in summary],
            "stages": stage_report,
            "screen_timings": screen_timings,
            "diffs": [[p, _fmt(o, 80), _fmt(n, 80)]
                      for p, o, n in (ctx.get("diffs").rows if ctx.get("diffs") else [])],
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"机器可读结果：{_rel(out_json)}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
