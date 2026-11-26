# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/resolve.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:meta/board_pools

resolve：**股票池的两层实现 + 按市场的 universe 读取**（股票集合层）。

> 2026-11-11 从 `src/equity_candidates/resolve.py` 迁入：`src/data/` 只留下载 / 存储位置 / 新鲜度与一致性，
> 股票集合（板池 IO、实验池解析、universe 读取、抓数名单）统一在 `equity_candidates/`，
> 且 `data/` 不再 import 本包（抓数名单由 `equity_candidates/fetch/ingest.py` 算好传给采数脚本）。

设计（2026-10-29 多市场改造）：

  第一层 基础板块池（落盘、零参数）
    A 股：`data/meta/board_pools/{cn_main,cn_gem,cn_star,cn_bj}.parquet`
          宽表 index=YYYYMMDD（有估值记录的交易日）、columns=ts_code、values=total_mv；
          只做「板块归属」一层，**不含** ST / 次新 / 市值截断 / 上市退市过滤。
    美股/港股：`board_pools/{us_all,hk_main,hk_gem}.parquet`
         单行快照宽表（index=[snapshot_date]、values=market_cap），由
         `meta/{us,hk}_stock_list.parquet` 的 `board` 列派生（美股 `board` 恒 `us_all`）。
    板块名是**全局唯一命名空间**（见 `data.contract.board`），美股只有 `us_all` 一块。

  第二层 实验池（不落盘、读取时按逻辑计算）
    `resolve_pool(spec)`：
      · cn 板块：板块并集 → 上市/退市（stock_list）→ ST 区间 → 次新 → **门槛条件**
        （`pool.filters`，AND；**不排序、不截断**：池 = 满足全部条件的板块成员）；
      · us/hk 板块：单行快照全清单（无 ST/次新/t-1/门槛条件概念，同样不截断）；
      · 跨市场混选直接报错（一个池只服务一个市场）。
    返回 `{日期: [ts_code, ...]}`，成员顺序恒按 ts_code 升序（可复现），下游可直接当池读。

  板块（2026-11-15 起是上界的唯一来源）：`board_union_codes(market, boards)` 给成员并集、
    `board_pool_days(market, boards)` 给日轴——两者都直接读基础板块池
    （`meta/board_pools/<board>.parquet`）。**全市场名单 `universe_*` 已整层下线**：
    用户口径只要「基础板块池 → 筛选后的池 → 候选股」三层。

为什么分两层：
  · 每日刷新只依赖「板块」这一层，与任何实验参数无关（池与策略真正解耦）；
  · 任意「板块组合 × 过滤开关」都在读取时算，不产生派生文件（不会文件爆炸）；
  · 「池停在某天」只剩几个基础池可查，机械校验简单（scripts/check_pool_freshness.py）。

**池口径（2026-11-11 用户裁定）**：候选池 = **板块并集** × 剔 ST × 剔次新 × `filters`
× **可选 `topk`**（按 **t-1 总市值**降序取前 K，**逐日重算**；缺省 `None` = 不截断）。
配置字段的唯一清单在 `equity_candidates.parse.candidate_fields::SPEC_KEYS`（未知键硬报错）。
基准池的建池口径 2026-11-03 起在 `src/benchmark/`（2026-11-12 起 `custom/rules.py::SMALLFREECAPLIQ_RULE`，配置在 `config/benchmark/custom/smallFreeCapLiq.yaml`），它不排序不截断。

**池门槛条件（2026-11-02 用户规则）**：池 = 板块并集 × 剔 ST × 剔次新 × `pool.filters`。
`filters` 是**条件列表，逐条 AND**（`< / <= / > / >=`），把「什么范围内的股票算合格成员」
写进配置；**它与「排序截断」是两件事**：`filters` 是范围（成员全量），`topk` 才是截断（取前 K）。
A 股缺省条件 = **小市值低流动指数**，阈值真身 `config/benchmark/custom/*.yaml`，由
`src/benchmark/custom/rules.py::SMALLFREECAPLIQ_RULE` 装载，`smallfreecapliq_filters()` / `smallfreecapliq_pool_block()` 从它派生
（配置层与基准指数因此不会两套数字；2026-11-03 从本模块迁出）：

    主板 ∪ 创业板 · 流通市值 < 25 亿 · 近 60 个交易日日均成交额 < 5000 万 · 剔 ST · 剔次新(60 交易日)

条件口径三条纪律：
  · **无前视**：全部条件用 **t-1 及以前**的观测（与 `point_in_time=t-1` 一致），当日收盘后即可定名单；
  · **缺数据即不合格**：点位型条件（`circ_mv` 等）的 NaN / 非正值一律判 False，不做 ffill、不猜；
  · **窗口口径与基准池逐字一致**：`avg_amount` = `fillna(0)` 后
    `rolling(window, min_periods=window).mean()`（停牌/未上市日按 0 成交额计入分母），
    与 `smallfreecapliq_members()` 相同——两处口径不一致会让「候选池」与「对照指数」变成两个东西
    （不用 0 填充时 2010-2016 的池会被打成 0 只）。

YAML 写法（**先市场、后板块短名**；单位显式且用该市场本币，禁止魔数）：

    stock_candidates:
      market: cn                       # 必填：cn / us / hk，一个池只覆盖一个市场
      boards: [main, gem]              # 市场内短名（cn: main/gem/star/bj）
      exclude_st: true
      exclude_new_days: 60
      filters:
        - {field: circ_mv,    op: "<", value: 25,   unit: 亿元}   # 人民币口径
        - {field: avg_amount, op: "<", value: 5000, unit: 万元, window: 60}

单位随市场本币：cn 元/万元/亿元、us 美元/万美元/亿美元、hk 港元/万港元/亿港元；
归一后一律落到**落盘单位**（`circ_mv/total_mv` 万元、`raw_amount` 千元），
`predict.yaml` 快照与条件指纹因此与币种词无关。

基准池（kind=benchmark，不参与每日刷新）→ **2026-11-03 已整体迁到中立层 `src/benchmark/`**：
  口径 `SMALLFREECAPLIQ_RULE` / 分派 `BENCHMARK_RULES` / 成分构建 `smallfreecapliq_members` / 口径守卫
  `check_smallfreecapliq_members` / 落盘 `save_smallfreecapliq_pool` / 重跑入口 `build_benchmark` 全在
  `src/benchmark/custom/`（阈值真身 `config/benchmark/custom/*.yaml`，池文件登记
  `src/benchmark/registry.py::BENCHMARK_POOLS`）。**本模块不再持有任何基准池口径**，只保留
  「板块并集 + ST/次新 + 门槛条件」这套通用解析。
  旧「万得微盘 400 / 自建微盘500 / 微盘 top100」三个基准已于 2026-11-02 整体下线（用户决议）。

对外接口：
  base_pool_path / load_base / save_base / build_base / build_all   基础板块池（IO + 构建，按 market 选数据源）
  resolve_pool(spec)                                    实验池（cn 逐日 / us-hk 快照）
  normalize_filters(filters)                            门槛条件归一（field/op/单位/窗口 → 落盘单位）
  board_union_codes / board_pool_days                   板块成员并集 / 板池日轴（上界唯一门面）
  pool_slug / pool_label                                报告/文件名用的池标识（带条件摘要）
  DAILY_REFRESH_BOARDS                                  每日刷新清单（A 股）

用法：
  from equity_candidates import resolve
  from benchmark.custom.rules import smallfreecapliq_pool_block
  pools.build_base("cn_main")                    # 重建 A 股主板基础池（分钟级；缺省按板块反查市场）
  pools.build_base("us_all", market="us")        # 显式市场：美股快照池（读 us_stock_list）
  pools.resolve_pool({"boards": ["main", "gem"], "start": "20100104"})   # 池 = 板块并集，不截断
  pools.resolve_pool(smallfreecapliq_pool_block())                               # A 股默认池（小市值低流动指数）
  pools.board_union_codes("cn", ["cn_main", "cn_gem"])   # 板块成员并集（面板列 / 抓数上界）
"""
from __future__ import annotations

import os
import sys
import time
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.store import paths as config  # noqa: E402
from data.contract.board import (  # noqa: E402
    ALL_BOARDS, BOARD_MARKET, ALL_BOARDS, HK_BOARDS, MARKET_BOARDS, MARKETS, US_BOARDS,
    board_label, board_of, market_key, market_of_boards, normalize_boards, same_market,
)
from .pool_core import POOL_BOARDS, _natural_days, board_of_code, st_matrix  # noqa: E402
from common.util.io import load_json, read_panel_str, save_json, save_panel  # noqa: E402

# 每日刷新清单（A 股）：抓数链路每次重建这些基础板块池（与任何实验参数无关）。
# 美股/港股板块池是「清单快照池」，由 `futu/us_stock_list.py` / `futu/hk_stock_list.py`
# 落清单后本地派生，不参与 A 股日线的每日刷新。
DAILY_REFRESH_BOARDS: Tuple[str, ...] = ALL_BOARDS

# 防「小样本污染正式产物」（2026-10-29 事故后加，两级阈值）：
#   MIN_AXIS_RATIO   —— 读侧：估值宽表的日轴短于交易日历的这个比例即视为「子集轴」，不得当全轴用
#   SHRINK_TOL       —— 写侧：新产物期数低于旧产物的这个比例时拒绝落盘（需 --allow-shrink 显式确认）
MIN_AXIS_RATIO: float = 0.5
SHRINK_TOL: float = 0.9

# 板块「开板日」：早于该日的空日在口径上属正常，之后出现空日即为数据/建池异常。
#   cn_gem  2009-10-30 创业板首批 28 家上市
#   cn_star 2019-07-22 科创板首批 25 家上市
#   cn_bj   2021-11-15 北交所开市（原精选层平移）
#   us_all / hk_* 为清单快照池，登记各自数据起点（美股日线 2010-01-01 / 港股日线 2010-01-01）
BOARD_INCEPTION: Dict[str, str] = {
    "cn_main": "19000101",
    "cn_gem": "20091030",
    "cn_star": "20190722",
    "cn_bj": "20211115",
    "us_all": "20100101",
    "hk_main": "20100101",
    "hk_gem": "20100101",
}

# 2026-11-15：`UNIVERSE_RULES`（全市场名单口径）随 `universe` 数据集整层下线。

# 基准池口径 / 建池实现 / 口径守卫 / 落盘 / 重跑入口 **全部在 `src/benchmark/custom/`**
# （2026-11-03 用户决议：它们是「指数定义」，不属数据层的池契约；配置文件同步迁到
#  `config/benchmark/custom/*.yaml`）。池文件登记仍在 `src/benchmark/registry.py::BENCHMARK_POOLS`。


# ============================================================================= #
# 一、基础板块池 IO
# ============================================================================= #
def base_pool_path(board: str) -> str:
    """基础板块池文件路径（data/meta/board_pools/{全局板块名}.parquet）。"""
    b = normalize_boards([board])[0] if board else ""
    if b not in POOL_BOARDS:
        raise SystemExit(f"[pools] 未知板块 {board!r}（可选 {list(POOL_BOARDS)}）")
    return os.path.join(config.BOARD_POOL_DIR, f"{b}.parquet")


def base_report_path(board: str) -> str:
    """基础板块池的构建报告路径（逐日只数、日期区间、规则快照）。"""
    b = normalize_boards([board])[0] if board else ""
    return os.path.join(config.BOARD_POOL_DIR, f"{b}_report.parquet")


def load_base(board: str) -> pd.DataFrame:
    """读基础板块池：index=YYYYMMDD（us/hk 为单行快照日）、columns=ts_code、values=市值。

    A 股：`board_pools/cn_*.parquet` 逐日宽表；
    美股/港股：`board_pools/us_all|hk_*.parquet` 单行快照宽表。
    """
    path = base_pool_path(board)
    if not os.path.exists(path):
        raise SystemExit(
            f"[pools] 基础池缺失：{path}\n"
            f"  请先跑：python scripts/fetch.py build --config <策略配置> --boards {board}")
    panel_df = read_panel_str(path)
    panel_df.index = panel_df.index.astype(str)
    return panel_df


def save_base(board: str, panel: pd.DataFrame, report: Optional[dict] = None) -> str:
    """落盘基础板块池 + 报告（panel 的列按代码排序，保证可复现）。"""
    path = base_pool_path(board)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    panel = panel.sort_index().reindex(columns=sorted(panel.columns)).astype("float32")
    save_panel(panel, path)
    if report is not None:
        save_json(report, base_report_path(board))
    return path


def base_days(board: str) -> List[str]:
    """基础池覆盖的交易日（升序）。"""
    return [str(trade_date) for trade_date in load_base(board).index]


# ============================================================================= #
# 二、基础板块池构建（每日刷新）
# ============================================================================= #
def _mv_axis_reason(days: List[str]) -> str:
    """日轴完整性检查：返回不可用原因（空串=可用）。

    2026-10-29 事故：小样本 `--limit 3` 把 `mv_total_mv` 重建成 3 行，建池/universe
    把这张残缺表当日轴，正式产物被写成 3 期。此后读数一律先验完整性：
      1. parquet 行数必须与 `_meta.json` 记录的 `n_rows` 一致（防半成品/写坏）；
      2. 轴长不得低于 `trade_cal` 的 `MIN_AXIS_RATIO`（防「子集轴」被当成全轴）。
    """
    try:
        # `read_meta` 是历史误调用（旧 `panel_cache` 也没有这个函数，异常被吞成「不校验」）：
        # 市场级元数据真身在 `wide_meta.read_market_meta`。
        from data.store import wide_meta
        meta = wide_meta.read_market_meta("cn")
        n_meta = int((meta.get("tables", {}).get("mv_total_mv") or {}).get("n_rows") or 0)
    except Exception:  # noqa: BLE001
        n_meta = 0
    if n_meta and len(days) != n_meta:
        return f"宽表 {len(days)} 行 != 元数据 {n_meta} 行（写到一半或被小样本重建）"
    tc = [str(trade_date) for trade_date in (load_json(config.TRADE_CAL, []) or [])]
    if tc and len(days) < len(tc) * MIN_AXIS_RATIO:
        return (f"日轴仅 {len(days)} 天，不足交易日历 {len(tc)} 天的 "
                f"{int(MIN_AXIS_RATIO * 100)}%（疑似小样本轴）")
    return ""


def mv_days(mv_dir: Optional[str] = None) -> List[str]:
    """基础池的构建日轴与时效基准（升序 YYYYMMDD）。

    2026-10-29 起估值是日线文件的列，**没有独立的按日目录**：日轴取
    `宽表分片 mv_total_mv` 的索引（= 有市值的交易日，随宽表重建自动更新）；
    宽表缺失或日轴不完整（见 `_mv_axis_reason`）时退化为 `trade_cal` 全量
    （`_base_from_cache` 会触发建表）。
    `mv_dir` 形参保留只为测试桩与临时目录。
    """
    if mv_dir and os.path.isdir(mv_dir):
        return sorted(file_name[:-len(".parquet")] for file_name in os.listdir(mv_dir) if file_name.endswith(".parquet"))
    try:
        from data.store import wide_store
        panel_df = wide_store.load("mv_total_mv")
        if panel_df is not None and len(panel_df):
            days = [str(trade_date) for trade_date in panel_df.index]
            bad = _mv_axis_reason(days)
            if bad:
                print(f"[pools] ⚠️ 估值宽表日轴不可用：{bad}；"
                      f"回退交易日历全量（请跑 wide_store.py --rebuild 重建宽表）", flush=True)
            else:
                return days
    except Exception:  # noqa: BLE001
        pass
    return [str(trade_date) for trade_date in (load_json(config.TRADE_CAL, []) or [])]


def cached_mv_loader(days: Sequence[str], sort_factor: str = "total_mv"
                     ) -> "Callable[[str], Any]":
    """按日估值加载器（读 `宽表分片 ` 宽表）。

    返回 `fun(d) -> {ts_code: {sort_factor: 值}}`；宽表不可用返回 None。
    """
    name = "mv_total_mv" if sort_factor == "total_mv" else "pb"
    key = "total_mv" if sort_factor == "total_mv" else "pb"
    try:
        from data.store import wide_store
        ds = [str(trade_date) for trade_date in days]
        got = wide_store.ensure([name], ds, verbose=False)
        if any(metric_value == "error" for metric_value in got.values()):
            return None
        panel_df = wide_store.load(name, ds)
        if panel_df is None:
            return None
    except Exception:  # noqa: BLE001
        return None

    def _load(trade_date: str) -> Any:
        trade_date = str(trade_date)
        if trade_date not in panel_df.index:
            return {}
        out = {}
        for stock_code, metric_value in panel_df.loc[trade_date].items():
            if metric_value == metric_value:                     # 非 NaN
                out[str(stock_code)] = {key: float(metric_value)}
        return out

    return _load


def latest_mv_day(mv_dir: Optional[str] = None) -> Optional[str]:
    """最新市值交易日（基础池时效校验的基准）。"""
    days = mv_days(mv_dir)
    return days[-1] if days else None


def _base_from_cache(board: str, all_days: List[str]) -> Optional[pd.DataFrame]:
    """从 mv_total_mv 宽表切片出「该板块且市值>0」的基础池；不可用返回 None。"""
    try:
        from data.store import wide_store
        # 不传 codes：让 ensure 用「表自身已有的列」（按日表是全市场列，别拿 stock_list 去比，
        # 那会因「stock_list 有、mv 从未出现」的退市票而误判为「新增股票」反复重建）
        got = wide_store.ensure(["mv_total_mv"], all_days, verbose=False)
        if any(metric_value == "error" for metric_value in got.values()):
            return None
        panel_df = wide_store.load("mv_total_mv", all_days)
        if panel_df is None:
            return None
        cols = [column for column in panel_df.columns if board_of_code(column) == board]
        sub = panel_df.reindex(columns=cols)
        sub = sub.where(sub > 0).dropna(axis=1, how="all")
        # 估值是日线 raw 的列，日线从 2010-01-04 起 → 更早的日期必然整行为空，
        # 直接丢掉（否则会被 `empty_days` 当成「开板后空日」而让建池自检失败）
        sub = sub.dropna(axis=0, how="all")
        sub.index = sub.index.astype(str)
        return sub.astype(float)
    except Exception:  # noqa: BLE001
        return None


def stock_list_path(market: str) -> str:
    """该市场的「全市场清单」路径（cn = tushare stock_list；us/hk = 富途清单）。"""
    market_key = str(market).strip().lower()
    if market_key == "cn":
        return config.STOCK_LIST
    if market_key == "us":
        return config.US_STOCK_LIST
    if market_key == "hk":
        return config.HK_STOCK_LIST
    raise SystemExit(f"[pools] 未知市场 {market!r}（可选 {list(MARKETS)}）")


def _base_from_stock_list(board: str, market: Optional[str] = None) -> pd.DataFrame:
    """美股/港股板块池：从 `meta/{us,hk}_stock_list.parquet` 派生「单行快照宽表」。

    结构：index=[snapshot_date]、columns=ts_code、values=market_cap。
    美股/港股**没有逐日估值宽表**，因此板块池就是抓清单那一刻的快照；
    逐日行情由日线数据集（`kline/us_daily`、`kline/hk_daily`）承担。

    `market` 由调用方（`build_base`）显式传入——**数据源按市场选，不在这里再反查板块**；
    缺省 None 时回退 `BOARD_MARKET.get(board)`。
    """
    market = market or BOARD_MARKET.get(board)
    if market == "us":
        panel = us_mv_panel()
        if panel is not None:
            codes_b, _ = _stock_list_board_codes(market)
            cols = [column for column in panel.columns if column in codes_b.get(board, set())]
            if not cols:
                raise SystemExit(
                    f"[pools] us_mv_panel 里没有 board={board} 的标的：清单 board 列不含 {board}"
                    f"（旧清单？）\n  修复：python scripts/fetch.py us-stock-list   # 重抓清单（board 恒 us_all）\n"
                    f"        python scripts/fetch.py build --config <配置>")
            return panel[cols].astype("float32")
    path = stock_list_path(market)
    rec = load_json(path, None)
    if not rec or not rec.get("ts_code"):
        cmd = ("python scripts/fetch.py us-stock-list" if market == "us"
               else "python scripts/fetch.py hk-stock-list")
        raise SystemExit(
            f"[pools] {market} 全市场清单缺失：{path}\n  请先跑：{cmd}")
    codes, boards = list(rec["ts_code"]), list(rec.get("board") or [])
    caps = list(rec.get("market_cap") or [])
    snaps = list(rec.get("snapshot_date") or [])
    snap = str(snaps[0]) if snaps else time.strftime("%Y%m%d")
    snap = snap.replace("-", "")
    pick, vals = [], []
    for i, stock_code in enumerate(codes):
        if (boards[i] if i < len(boards) else None) != board:
            continue
        cap = caps[i] if i < len(caps) else None
        try:
            cap_value = float(cap)
        except (TypeError, ValueError):
            cap_value = float("nan")
        if not (cap_value == cap_value) or cap_value <= 0:          # 与 A 股基础池同口径：市值必须为有限正值
            continue
        pick.append(str(stock_code))
        vals.append(cap_value)
    if not pick:
        raise SystemExit(
            f"[pools] {board} 快照池为空：{path} 里没有 board={board} 且有市值的标的\n"
            f"  旧清单（board 列为交易所名）不再兼容，请重抓：\n"
            f"    python scripts/fetch.py {market}-stock-list\n"
            f"    python scripts/fetch.py build --config <配置>")
    return pd.DataFrame([vals], index=[snap], columns=pick).astype("float32")


# --------------------------------------------------------------------------- #
# 美股逐日市值面板（2026-11-12）：替代「单行清单快照」
# --------------------------------------------------------------------------- #
def us_mv_panel() -> Optional[pd.DataFrame]:
    """读 `meta/us_mv_panel`（index=交易日 × columns=ts_code，values=总市值美元）；缺则 None。

    真身：`src/data/sources/us_mv.py::build_us_mv`（股本按 SEC 公告日对齐 × 不复权收盘）。
    """
    panel_path = getattr(config, "US_MV_PANEL", "")
    if not panel_path or not os.path.exists(panel_path):
        return None
    panel_df = read_panel_str(panel_path)
    if panel_df is None or panel_df.empty:
        return None
    panel_df.index = panel_df.index.astype(str)
    return panel_df.sort_index()


def _stock_list_board_codes(market: str) -> tuple:
    """`({board: set(codes)}, all_codes)` —— 板块归属仍以清单的 `board` 列为准（面板只有市值）。"""
    rec = load_json(stock_list_path(market), None) or {}
    codes = [str(stock_code) for stock_code in (rec.get("ts_code") or [])]
    boards = list(rec.get("board") or [])
    out: Dict[str, set] = {}
    for i, stock_code in enumerate(codes):
        b = str(boards[i]) if i < len(boards) else ""
        out.setdefault(b, set()).add(stock_code)
    return out, set(codes)


def _resolve_us_daily_pool(sp: Dict, days: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:
    """美股逐日池：`board 并集 → 面板市值 → t-1 → topk`（与 A 股同口径，无 ST/次新/门槛概念）。

    为什么单独一段而不复用 cn 分支：A 股那条链还有 ST 区间/次新/门槛条件/最小成员守卫，
    共用会把美股路径拖进四套它用不到的语义；这里只保留「t-1 + 截断」两件事（各 5 行）。
    """
    if sp.get("filters"):
        raise SystemExit(
            "[pools] 美股逐日市值面板只提供「按总市值排序截断（topk）」，filters 未接入：\n"
            f"  收到 {sp['filters']}；需要市值门槛请改用 topk，或在 `us_mv_panel` 上新增字段后接进本函数。\n"
            "  （旧「单行快照」实现也仅支持 total_mv，且已随 2026-11-12 PIT 改造下线）")
    panel = us_mv_panel()
    if panel is None:
        raise SystemExit(
            "[pools] 美股逐日市值面板缺失：`data/meta/us_mv_panel.parquet`\n"
            "  先跑：python scripts/fetch.py us-shares   # SEC 历史股本\n"
            "        python scripts/fetch.py us-mv       # 派生逐日总市值")
    board_map, _ = _stock_list_board_codes("us")
    cols: List[str] = []
    for b in sp["boards"]:
        for stock_code in board_map.get(str(b), set()):
            if stock_code in panel.columns and stock_code not in cols:
                cols.append(stock_code)
    if not cols:
        raise SystemExit(f"[pools] 美股面板里没有 boards={sp['boards']} 的成分")
    vals = panel[cols].to_numpy(dtype="float64")
    dates = [str(trade_date) for trade_date in panel.index]

    start, end = str(sp.get("start") or "20070104"), str(sp.get("end") or "20990101")
    win = [i for i, trade_date in enumerate(dates) if start <= trade_date <= end]
    if days is not None:
        want = {str(trade_date) for trade_date in days}
        pos = [i for i, trade_date in enumerate(dates) if trade_date in want]
        if not pos:
            return {}
        lo = max(0, min(pos) - 1)
        win = [i for i in range(lo, max(pos) + 1) if start <= dates[i] <= end]
    if not win:
        return {}

    topk = sp.get("topk") or None
    n = int(topk["n"]) if topk else 0
    desc = str((topk or {}).get("order") or "desc") != "asc"
    out: Dict[str, List[str]] = {}
    for i in win:
        prev = vals[i - 1] if i > 0 else vals[i]          # t-1；首日退化为当日（与 A 股一致）
        ok = np.isfinite(prev) & (prev > 0)
        row_positions = np.flatnonzero(ok)
        if n and len(row_positions) > n:
            order = np.argsort(-prev[row_positions] if desc else prev[row_positions], kind="mergesort")[:n]
            row_positions = row_positions[order]
        out[dates[i]] = sorted(cols[j] for j in row_positions)
    return out


def build_base(board: str, days: Optional[Sequence[str]] = None,
               mv_dir: Optional[str] = None, limit: int = 0,
               progress_every: int = 500, use_cache: bool = True,
               market: Optional[str] = None) -> pd.DataFrame:
    """构建单个板块的基础池。

    **数据源按 `market` 选**（2026-11-02 统一，不再在函数体内按板块前缀自己推导）：

    · `market="cn"`：逐日从 `宽表分片 mv_total_mv`（全市场列）切出
      「属于该板块且市值>0」的股票 → 逐日宽表（index=交易日）；
    · `market="us"` / `"hk"`：从 `meta/{market}_stock_list.parquet` 派生单行快照宽表
      （无逐日估值），逐日行情由 `kline/{market}_daily` 承担。

    `market=None` 时按板块反查（`data.contract.board.market_of_boards`），与本函数改造前
    行为逐位一致；显式给 `market` 但与该板块所属市场不一致 → `SystemExit`（不静默取一个）。

    只做板块归属 + 市值这一层（不剔 ST / 次新 / 不截断）：这些是池逻辑，见 resolve_pool。
    `days` 只对 cn 板块有意义；`limit` 只处理前 N 天（小样本试跑）。
    """
    b = normalize_boards([board])[0] if board else ""
    if b not in POOL_BOARDS:
        raise SystemExit(f"[pools] 未知板块 {board!r}（可选 {list(POOL_BOARDS)}）")
    mkt = market_of_boards([b], market)
    if mkt != "cn":
        panel = _base_from_stock_list(b, mkt)
        if progress_every:
            print(f"  [{b}] 清单快照（{mkt}）：{panel.shape[0]} 天 × {panel.shape[1]} 只",
                  flush=True)
        return panel

    all_days = [str(trade_date) for trade_date in (days if days is not None else mv_days(mv_dir))]
    if limit:
        all_days = all_days[: int(limit)]
    if not all_days:
        raise SystemExit(f"[pools] 板块 {b} 无交易日可建（检查 宽表分片 mv_total_mv）")

    # 估值已是日线文件的列，**没有按日文件可回退**：统一走 mv_total_mv 宽表切片
    panel = _base_from_cache(b, all_days)
    if panel is None:
        raise SystemExit(
            "[pools] 估值宽表 mv_total_mv 不可用：估值现在是 kline/ashare_daily/raw 的列，"
            "请先跑 `python scripts/fetch.py fetch-data --task kline` 重建宽表")
    if progress_every:
        print(f"  [{b}] 缓存切片：{panel.shape[0]} 天 × {panel.shape[1]} 只", flush=True)
    return panel


def empty_days(board: str, panel: pd.DataFrame) -> List[str]:
    """板块开板之后的空日（口径上不应出现；早于开板日的空日不算问题）。"""
    inception = BOARD_INCEPTION.get(board, "19000101")
    sizes = panel.notna().sum(axis=1)
    return [trade_date for trade_date, n in sizes.items() if int(n) == 0 and str(trade_date) >= inception]


def build_base_report(board: str, panel: pd.DataFrame, limit: int = 0) -> dict:
    """基础池构建报告（落 board_pools/{board}_report.parquet）。"""
    sizes = panel.notna().sum(axis=1)
    dates = list(panel.index)
    return {
        "board": board,
        "n_dates": int(len(dates)),
        "date_range": [dates[0], dates[-1]] if dates else [],
        "n_codes": int(panel.shape[1]),
        "n_pairs": int(sizes.sum()),
        "per_day": {"min": int(sizes.min()) if len(sizes) else 0,
                    "median": int(sizes.median()) if len(sizes) else 0,
                    "max": int(sizes.max()) if len(sizes) else 0},
        "rule": ("板块归属（board_of）+ 市值>0；ST/次新/市值截断由实验 pool 块在读取时施加"
                 if BOARD_MARKET.get(board) == "cn"
                 else "清单快照池（meta/{us,hk}_stock_list 的 board 列 + market_cap>0）"),
        "limit": int(limit or 0),
    }


def build_all(boards: Iterable[str] = DAILY_REFRESH_BOARDS, days: Optional[Sequence[str]] = None,
              mv_dir: Optional[str] = None, limit: int = 0,
              market: Optional[str] = None) -> Dict[str, str]:
    """重建多个基础板块池，返回 {board: 落盘路径}；结束即断言「无空池」。

    `market` 透传给 `build_base`（缺省 None = 逐板块反查，行为与改造前一致）。
    """
    out = {}
    for board in boards:
        panel = build_base(board, days=days, mv_dir=mv_dir, limit=limit, market=market)
        empty = empty_days(board, panel)
        if empty:
            raise SystemExit(f"[pools] 板块 {board} 出现 {len(empty)} 个空日（首例 {empty[0]}），"
                             f"检查估值数据是否缺失")
        out[board] = save_base(board, panel, build_base_report(board, panel, limit=limit))
        print(f"[pools] {board}: {panel.shape[0]} 天 × {panel.shape[1]} 只 -> {out[board]}", flush=True)
    return out


# ============================================================================= #
# 三、实验池解析（读取时施加逻辑）
# ============================================================================= #
# 三之一、池门槛条件（`pool.filters`；2026-11-02 用户规则 = 小市值低流动指数）
# --------------------------------------------------------------------------- #
# 设计要点（改动前先读）：
#   · **AND 列表**：逐条施加，成员必须同时满足全部条件（不做 OR / 嵌套 / 区间语法）；
#   · **单位显式且按市场本币**（2026-11-03 用户规则）：cn 写「元/万元/亿元」，us 写
#     「美元/万美元/亿美元」，hk 写「港元/万港元/亿港元」；币种词只在 `MARKET_CURRENCY`
#     声明一次，`FILTER_FIELDS` 只声明「该指标能用量级」，换算因子由两处相乘得出。
#     跨市场币种（cn 池写「亿美元」）在归一期当场报错，不静默换算；
#   · **落盘单位不变**：归一后一律是 `万元 / 千元 / %`——`predict.yaml` 快照、
#     `smallfreecapliq_filters()`、条件指纹与既有产物目录名因此不受币种词影响；
#   · **无前视**：条件全部按 t-1 及以前观测（`_metric_panel` 的 lag），与 `point_in_time=t-1` 一致；
#   · **缺数据即不合格**：NaN / 非正一律 False，不 ffill、不猜；
#   · **窗口护栏**：`avg_amount` 的 rolling 用 `min_periods=window`（与基准池 `members()` 逐字一致），
#     停牌/未上市日按 0 成交额计入分母；窗口未满 → NaN → 判不合格（缺数据即不合格）。
#

#: 量级词 → 相对 base 的倍率（**与市场无关**：币种只换名字，不换数值）
# ==== filters 归一/人话已迁到 `equity_candidates.parse.filters`（2026-11-11 三层重构）====
from equity_candidates.parse.topk import parse_topk  # noqa: E402
from equity_candidates.parse.filters import (  # noqa: E402  —— 归一/人话在解析层，本模块只施加到面板
    FILTER_FIELDS,
    FILTER_KEYS,
    MARKET_CURRENCY,
    FILTER_OPS,
    UNIT_SCALE,
    _compare,
    filter_report,
    filter_text,
    filters_flat,
    flatten_all,
    market_units,
    normalize_filters,
    units_of,
)
from .pool_guard import (  # noqa: E402  —— 池最小成员守卫内核（选级 / 报告），基准指数侧也调这一份
    choose_rungs,
    guard_enabled as guard_on,
    guard_summary,
    normalize_guard,
    rung_filters,
)
def _filters_tag(sp: Dict) -> str:
    """条件摘要（slug 用）：等于某条自建指数 → 小写标识；其它条件 → `f<6 位指纹>`；无条件 → 空串。

    slug 是**产物目录/文件名**的一部分，沿用全小写形态（`main_gem_smallfreecapliq`），
    与指数 key 的驼峰写法（`smallFreeCapLiq`）刻意不同：目录名不参与配置解析，小写更稳定。
    """
    filt = sp.get("filters")
    if not filt:
        return ""
    flat = flatten_all(filt)          # 含 any / not → None（不可能是某条指数口径）
    # 延迟 import：`benchmark/custom/pool_rules.py` 顶层 import 本模块（复用 resolve_pool / st_matrix），
    # 这里若在模块级 import 它就会成环。只在「有门槛条件」这条命名路径上付一次 import 成本。
    from benchmark.custom.rules import is_smallcap_pool, is_smallfreecapliq_pool  # noqa: PLC0415
    if flat is not None and is_smallfreecapliq_pool(sp):
        return "smallfreecapliq"
    if flat is not None and is_smallcap_pool(sp):
        return "smallcap"
    import hashlib
    import json as _json
    raw = _json.dumps(filt, sort_keys=True, ensure_ascii=False)   # 整棵树（含逻辑结构）
    return "f" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]


def spec_dict(spec: Any) -> Dict[str, Any]:
    """PoolSpec（数据类）或 dict -> 规范化 dict（缺省值 + 板块名校验在此唯一给出）。

    `boards` 一律归一成**全局板块名**（`cn_main`…）；`market` 由板块推导（一个池只服务一个市场）。

    **池口径（2026-11-11 起）**：候选池 = **板块并集** × 剔 ST × 剔次新 × 范围条件（`filters`）
    × **可选 `topk`**（按 **t-1 总市值**降序取前 K，**逐日重算**）。`topk` 缺省 `None` = 不截断
    （默认路径与 2026-11-11 之前逐位一致）。写 `sort_factor` / `ascending` / `size` 这类旧字段
    在字段解析层就报「未知字段」（`equity_candidates.parse.candidate_fields::SPEC_KEYS` 是唯一字段清单）。

    **次新口径（2026-11-01 用户决议）**：`exclude_new_days` **缺省不剔**（`None`）——
    候选范围 = 板块全量成员，刚上市的新股也在内。要复现 2026-11-01 之前的历史结论，
    必须在该实验的 `pool` 块显式写 `exclude_new_days: 60`。

    **门槛条件（2026-11-02 用户规则）**：`filters` 归一成**落盘单位**的元组（见
    `normalize_filters`）。本函数只做「原样归一」，**不注入缺省**——缺省池由 YAML 解析层
    `config/adapter.py::parse_pool_spec` 注入；`predict/*/predict.yaml` 这类冻结
    快照读回来仍是「无门槛」，不会因缺省变化而让线上选股范围与已训练权重错配。
    """
    get = (lambda k, trade_date=None: spec.get(k, trade_date)) if isinstance(spec, dict) else \
        (lambda k, trade_date=None: getattr(spec, k, trade_date))
    # 板块两种写法都收：全局名（`cn_main`，内部表示）/ 市场内短名（`main` + `market`）。
    # 2026-11-13 起 `pool_block()` 与指数 yaml 用**短名**（与 train.yaml 同构），
    # 这里按 `market` 线索归一，老调用方写全局名也照旧可用。
    _raw_boards = get("boards", ALL_BOARDS)
    if isinstance(_raw_boards, str):                 # 逗号串写法（旧 YAML / 命令行）
        _raw_boards = [item for item in _raw_boards.replace("，", ",").split(",") if item.strip()]
    _mkt_hint = str(get("market", "") or "").strip().lower()
    if not isinstance(spec, dict):
        # **已解析对象**（`CandidatesSpec` / `PoolSpec`）：`boards` 在构造时已归一成全局名，
        # `market` 只是溯源字段。若仍按 `market` 线索二次归一，会把 `cn_main` 当短名而报错
        # （2026-11-13 回归：`parse_spec(...) → resolve_pool(spec)` 直接炸）。
        boards = normalize_boards(tuple(_raw_boards)) or tuple(ALL_BOARDS)
    elif any("_" in str(b).strip() for b in (_raw_boards or ())):
        # **dict 里的全局名**（`predict.yaml` 的 `data_dependencies.pool.spec` 快照、
        # 老调用方）：已带市场前缀，只做校验、不再按 `market` 二次归一。
        boards = normalize_boards(tuple(_raw_boards)) or tuple(ALL_BOARDS)
    elif _mkt_hint:
        from data.contract.board import normalize_boards_in   # noqa: PLC0415
        boards = normalize_boards_in(_mkt_hint, _raw_boards) or tuple(ALL_BOARDS)
    else:
        boards = normalize_boards(_raw_boards) or tuple(ALL_BOARDS)
    mkt = same_market(boards)
    is_cn = mkt == "cn"
    return {
        "boards": boards,
        "market": mkt,
        # ST 只对 A 股有意义（港美无 ST 概念）；**次新三市场都支持**（2026-11-11）：
        # cn 用交易日（`trade_cal`），us/hk 用自然日（清单只有 `list_date`、没有逐日上市序列；
        # 美股市值自 2026-11-12 起已逐日，见 `_resolve_us_daily_pool`）。
        "exclude_st": bool(get("exclude_st", True)) if is_cn else False,
        # 2026-11-01 起缺省不剔次新（用户决议：扩大选股范围）；三市场同一语义、不同时间单位
        "exclude_new_days": (get("exclude_new_days", None) or None),
        "filters": normalize_filters(get("filters", None), market=mkt or "",
                                     where="该池定义"),
        # 截断（2026-11-11）：{field, n, order} —— 按 t-1 该指标取前 N，逐日重算；None = 不截断
        "topk": parse_topk(get("topk", None), market=mkt or "cn", where="该池定义"),
        # 池最小成员守卫（2026-11-13）：{min_members, relax}；None = 不启用。
        # 阶梯与基准指数**同一份**（`config/benchmark/custom/<名>.yaml::guard`），选级逻辑
        # 走 `equity_candidates/pool_guard.py`（全仓库一份），两处口径因此不会漂移。
        "guard": normalize_guard(get("guard", None), normalize_filters(
            get("filters", None), market=mkt or "", where="该池定义"),
            market=mkt or "", where="该池定义 的 guard"),
        # 溯源：解析自哪条自建指数（`predict.yaml` 里写 `collection: <名>`）；空串 = 内联池
        "collection": str(get("collection", "") or ""),
        "point_in_time": str(get("point_in_time", "t-1") or "t-1"),
        "start": str(get("start", "20070104") or "20070104"),
        "end": str(get("end", "20990101") or "20990101"),
        "label": str(get("label", "") or ""),
    }


def _slug_board(board: str) -> str:
    """板块 -> slug 用短名：A 股去掉 `cn_` 前缀（`main_gem_all`、`gem_all`…）。"""
    return board[3:] if board.startswith("cn_") else board


def pool_slug(spec: Any) -> str:
    """池标识（报告/文件名用）：`<板块并集>_all`，带门槛条件时追条件摘要。

    示例：`main_gem_all`（无门槛）/ `main_gem_smallfreecapliq`（= 小市值低流动指数）/
    `main_gem_f3a91c`（自定义条件，`f` + 六位指纹，保证不同条件不共用结果目录）。

    `topk` 非空时追加 `_top{K}_{field}`（例：`main_gem_all_top500_total_mv`、
    `main_gem_all_top500_circ_mv`）——**必须带排序字段**：`smallCap500`（总市值）与
    `smallFreeCap500`（流通市值）的板块与条件指纹完全相同，只写 `_top500` 会共用结果目录。
    无截断仍以 `_all` 结尾。
    ⚠️ 历史产物里的 `main_gem_top500` 是 2026-10-31 已下线的「微盘截断池」（全期末期市值 Top500），
    与本口径（t-1 逐日重算）**不同名同义**，不可直接对照。
    """
    sp = spec_dict(spec)
    boards = "_".join(_slug_board(b) for b in sp["boards"])
    tag = _filters_tag(sp)
    base = f"{boards}_all" if not tag else f"{boards}_{tag}"
    topk = sp.get("topk")
    if not topk:
        return base
    if not isinstance(topk, Mapping):
        # 旧交付物（2026-11-11 前）把 topk 写成标量（`topk: 10`）；新口径必须给
        # `{field, n, order}`。静默按标量算出 slug 会让「旧快照 vs 新池口径」混在一起。
        raise SystemExit(
            f"[pools] pool_slug 收到标量 topk={topk!r}：2026-11-11 起 topk 必须写成 "
            f"{{field: total_mv, n: {topk}, order: desc}}。\n"
            f"  这是旧交付物 / 旧配置的形态：重训（python train.py --config <实验>/train.yaml）"
            f"后重新发布（python scripts/publish.py <实验目录>），不要手改线上文件")
    n = topk.get("n")
    # 追加排序字段：`smallCap500`（总市值 top500）与 `smallFreeCap500`（流通市值 top500）的
    # 板块 + 条件指纹完全相同，只写 `_top{N}` 会落到同一个结果目录（2026-11-18 修）。
    return f"{base}_top{int(n)}_{topk.get('field')}" if n else base


def pool_label(spec: Any) -> str:
    """池展示名（报告/邮件）：显式 label > 默认指数名 > 「主板+创业板全板块」+条件摘要。"""
    sp = spec_dict(spec)
    if sp["label"]:
        return sp["label"]
    # 延迟 import 打破环（同 `_filters_tag`）：默认池要显示指数的中文名
    from benchmark.custom.rules import SMALLFREECAPLIQ_RULE, SMALLCAP_RULE, is_smallfreecapliq_pool, is_smallcap_pool  # noqa: PLC0415
    if is_smallfreecapliq_pool(sp):
        return str(SMALLFREECAPLIQ_RULE["label"])
    if is_smallcap_pool(sp):
        return str(SMALLCAP_RULE["label"])
    board_text = "+".join(board_label(b) for b in sp["boards"])
    if not sp["filters"]:
        return f"{board_text}全板块"
    cond = " 且 ".join(filter_report(sp["filters"], sp["market"] or "cn"))
    return f"{board_text}（{cond}）"


# --------------------------------------------------------------------------- #
# 门槛条件的指标面板与掩码（进程内缓存 + 整表向量化，红线 9）
# --------------------------------------------------------------------------- #
#: 指标面板缓存：`(宽表名, 均值窗口, lag) -> (磁盘版本戳, 面板)`
#: `resolve_pool` 一轮链路被调 10+ 次，两张宽表各 60~80MB（一次重读+rolling 约 4.5s），
#: **禁止每次重读重算**；缓存上限 4 张（先进先出淘汰）。
#: ⚠️ 键里**不含数据版本**，而线上每日推理是「先抓数写盘、后推理读盘」的同一个进程，
#: 所以 value 必须带 `wide_meta.field_stamp()` 的戳、**每次取用前重读戳**（约 0.02ms），
#: 戳变了就作废重算。2026-11-24 事故：抓数计划阶段（为算按票名单）先解了一次池，把
#: 「截至昨日」的门槛矩阵缓存住；抓数写入当日后仍命中该缓存 → 当日 t-1 掩码整列为空
#: → 误报「当日池为空」。
_METRIC_CACHE: Dict[Tuple[str, int, int], Tuple[str, pd.DataFrame]] = {}
_METRIC_CACHE_MAX: int = 4


def clear_metric_cache() -> None:
    """清空门槛指标面板缓存（**抓数写盘后应当调用**）。

    正确性不靠它（每条缓存自带磁盘戳自校验，戳一变必然作废），它只省掉一次
    「读戳 → 发现不一致 → 重算」的 4.5s，并让日志少一条「戳变化」提示。
    """
    _METRIC_CACHE.clear()


def _table_stamp(table: str) -> str:
    """该门槛宽表当前的磁盘版本戳；读不到返回空串 = 不可校验（取用方必须重算）。"""
    try:
        from data.store import wide_meta, wide_store

        market = str(getattr(wide_store, "MARKET", "") or "cn")
        return str(wide_meta.field_stamp(market, table).get("stamp") or "")
    except Exception:                                             # noqa: BLE001
        return ""


def _metric_panel(table: str, window: int, lag: int) -> Optional[pd.DataFrame]:
    """条件指标面板（全交易日 × 全股票，float32）：`window>1` 取 rolling 均值，再 `shift(lag)`。

    · `lag=1` 即 t-1 口径（无前视）：当日名单只用上一交易日及以前的观测；
    · rolling 口径与基准池 `smallfreecapliq_members` **逐字一致**：`fillna(0)` 后
      `rolling(window, min_periods=window)`——停牌/未上市日按 0 成交额计入分母
      （不这么做，2010-2016 的池会被打成 0 只；两处口径必须相同，否则「候选池」与
      「对照指数」是两个东西）；
    · 求和/均值走 float64 中间量再落 float32（项目 dtype 纪律：求和不用 float32）；
    · **缓存跟着磁盘戳失效**（2026-11-24）：命中前重读 `wide_meta.field_stamp`，戳不同即重算。
    宽表不可用返回 None（调用方报错，不静默放行）。
    """
    key = (str(table), int(window or 0), int(lag or 0))
    stamp_before = _table_stamp(table)
    hit = _METRIC_CACHE.get(key)
    if hit is not None:
        if stamp_before and hit[0] == stamp_before:
            return hit[1]
        _METRIC_CACHE.pop(key, None)
        print(f"[metric] {table} 磁盘戳变化（{hit[0] or '—'} → {stamp_before or '—'}）"
              f"→ 重算门槛矩阵", flush=True)
    try:
        from data.store import wide_store
    except Exception:                                             # noqa: BLE001
        return None
    panel_df = wide_store.load(table)
    if panel_df is None:
        wide_store.ensure([table], verbose=False)
        panel_df = wide_store.load(table)
    if panel_df is None:
        return None
    win = int(window or 0)
    if win > 1:
        out = panel_df.fillna(0.0).astype("float64").rolling(window=win, min_periods=win).mean()
    else:
        out = panel_df.astype("float64")
    if lag:
        out = out.shift(int(lag))
    # 窗口类指标（日均成交额）**必须留 float64**：均值落在阈值上时 float32 会把
    # 49999.998 存成 50000.0，导致「< 5000万」的边界股被误剔（实测 20101208 漏掉 1 只，
    # 与基准池 `members()` 的 float64 口径不一致）。点位型指标（市值）float32 足够且省内存。
    out = out.astype("float64" if win > 1 else "float32")
    stamp_after = _table_stamp(table)
    if stamp_after != stamp_before:
        # 读盘期间数据又被改写 → 本份不可信：戳置空，下次取用必然重算
        print(f"[metric] {table} 读盘期间磁盘戳又变了（{stamp_before or '—'} → "
              f"{stamp_after or '—'}），本次结果不入缓存", flush=True)
    if len(_METRIC_CACHE) >= _METRIC_CACHE_MAX:
        _METRIC_CACHE.pop(next(iter(_METRIC_CACHE)))
    _METRIC_CACHE[key] = (stamp_after if stamp_after == stamp_before else "", out)
    return out


def _filter_leaves(node: Any) -> List[Mapping[str, Any]]:
    """条件树 → 叶子条件列表（`all` / `any` / `not` 逐层展开）。"""
    if not isinstance(node, Mapping):
        return []
    if "all" in node:
        return [leaf for child in node["all"] for leaf in _filter_leaves(child)]
    if "any" in node:
        return [leaf for child in node["any"] for leaf in _filter_leaves(child)]
    if "not" in node:
        return _filter_leaves(node["not"])
    return [node] if node.get("field") else []


def filter_coverage(spec: Any, days: Sequence[str]) -> List[Dict[str, Any]]:
    """门槛指标「磁盘覆盖到哪天」——池为空时区分**数据未到**与**口径筛空**的唯一依据。

    逐张门槛宽表返回 `{"table", "need_day", "last_day", "covered", "stamp"}`，
    `covered = last_day >= need_day`（`need_day` = 传入日轴的最大值）。覆盖不足即「数据未到」：
    报错文案要给表名与最后可用日，**不许再说成「当日无合格成员」**（2026-11-24 事故的教训）。
    """
    sp = spec_dict(spec)
    need_day = max((str(trade_date) for trade_date in days), default="")
    if not need_day:
        return []
    market = str(sp.get("market") or "")
    if not market:
        try:
            from data.store import wide_store

            market = str(getattr(wide_store, "MARKET", "") or "cn")
        except Exception:                                         # noqa: BLE001
            market = "cn"
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for leaf in _filter_leaves(sp.get("filters")):
        table = str((FILTER_FIELDS.get(str(leaf.get("field"))) or {}).get("table") or "")
        if not table or table in seen:
            continue
        seen.add(table)
        info: Dict[str, Any] = {"table": table, "need_day": need_day,
                                "last_day": "", "covered": False, "stamp": ""}
        try:
            from data.store import wide_meta

            info.update(wide_meta.field_stamp(market, table))
            info["covered"] = bool(info["last_day"]) and str(info["last_day"]) >= need_day
        except Exception:                                         # noqa: BLE001
            pass
        out.append(info)
    return out


def _eval_filters(node: Mapping[str, Any], days: Sequence[str],
                  cols: Sequence[str],
                  point_in_time: str = "t-1") -> Optional[np.ndarray]:
    """条件**表达式树** → 掩码矩阵（rows=days, cols=cols, True=当日满足）。

    递归语义（2026-11-11 起，`filters` 支持与或非）：
      · 叶子 `{field, op, value, unit, window}` → 该字段 t-1 面板的比较；
      · `{"all": [...]}` → 逐个子节点按位 `&`；
      · `{"any": [...]}` → 逐个子节点按位 `|`；
      · `{"not": 节点}` → 按位 `~`。
    叶子层面仍是「缺数据（NaN / 非正）一律 False，不做 ffill」。

    返回 `None` 表示「宽表不可用」——调用方必须报错，不能当成「无条件放行」。
    """
    if not node:
        return None
    lag = 0 if str(point_in_time) == "t0" else 1
    day_list = [str(trade_date) for trade_date in days]
    col_list = [str(stock_code) for stock_code in cols]
    shape = (len(days), len(cols))

    def _leaf(field_name: Dict) -> Optional[np.ndarray]:
        meta = FILTER_FIELDS.get(str(field_name.get("field")), {})
        panel = _metric_panel(meta.get("table", ""), int(field_name.get("window") or 0), lag)
        if panel is None:
            return None
        sub = panel.reindex(index=day_list, columns=col_list)
        # 读取侧统一 float64 再比较：阈值是 float64，用 float32 比较会在边界上翻面
        vals = sub.to_numpy(dtype="float64", na_value=np.nan)
        return np.isfinite(vals) & (vals > 0) & _compare(vals, str(field_name.get("op")), float(field_name["value"]))

    if "all" in node:
        acc = np.ones(shape, dtype=bool)
        for child in node["all"]:
            child_mask = _eval_filters(child, days, cols, point_in_time)
            if child_mask is None:
                return None
            acc &= child_mask
        return acc
    if "any" in node:
        acc = np.zeros(shape, dtype=bool)
        got = False
        for child in node["any"]:
            child_mask = _eval_filters(child, days, cols, point_in_time)
            if child_mask is None:
                return None
            acc |= child_mask
            got = True
        return acc if got else None
    if "not" in node:
        child_mask = _eval_filters(node["not"], days, cols, point_in_time)
        return None if child_mask is None else ~child_mask
    return _leaf(node)


def _filter_mask(filters: Mapping[str, Any], days: Sequence[str],
                 cols: Sequence[str],
                 point_in_time: str = "t-1") -> Optional[np.ndarray]:
    """兼容壳：`filters` 现在是表达式树（旧扁平列表已由 `normalize_filters` 包成 `all`）。"""
    return _eval_filters(filters, days, cols, point_in_time)


def resolve_end(value: Any,
                trade_days: Optional[Sequence[str]] = None) -> str:
    """把 `pool.end` 归一成**实际交易日**：`now` / `null` / 空 / 超出数据末端 → 数据末端。

    语义（2026-10-28 起）：`pool.end` 是**全链路截止日**（池名单 / 筛选 / 合成 / 回测 / 报告），
    最晚就是今天（数据末端），可以提前截止；写未来日期在 `adapter` 就报错。
    """
    days = [str(trade_date) for trade_date in (trade_days or load_json(config.TRADE_CAL, []) or [])]
    last = days[-1] if days else "20990101"
    raw = "" if value is None else str(value).strip()
    if not raw or raw.lower() in ("now", "null", "none", "latest"):
        return last
    if not (len(raw) == 8 and raw.isdigit()):
        raise SystemExit(f"[pools] pool.end 非法：{value!r}（应为 now / null / YYYYMMDD）")
    return min(raw, last)          # 超过数据末端一律按末端（历史配置里的 20990101 也走这条）


#: topk 提示只打一次（多变体/多日解析时不刷屏）；元素 = (n, field, desc)
_TOPK_NOTICED: set = set()

#: 池最小成员守卫提示只打一次；元素 = (collection, min_members)
_GUARD_NOTICED: set = set()

#: 快照池「返回全量」提示只打一次（多变体/多日解析时不刷屏）
_SNAPSHOT_POOL_NOTICED: set = set()


def _snapshot_leaf(vals: Any, cols: Sequence[str], field_name: Mapping[str, Any],
                   market: str) -> Optional[np.ndarray]:
    """快照行上的单个叶子条件（**只有总市值 `total_mv` 有数据**，其余字段硬报错）。"""
    if True:
        field = str(field_name.get("field"))
        meta = FILTER_FIELDS.get(field) or {}
        if meta.get("table") != "mv_total_mv":
            raise SystemExit(
                f"[pools] market={market} 的 filters 字段 {field!r}（{meta.get('desc', field)}）不可用：\n"
                f"  {market} 板块池是**单行清单快照**，只有总市值（total_mv）一列；\n"
                f"  该条件需要逐日宽表 {meta.get('table')!r}，现在取不到。\n"
                f"  两条路：① 只用 total_mv 写条件；② 先补该市场的逐日估值/成交额数据"
                f"（见 docs/01_运维/数据_采集手册_编排与存储.md 第九章），再把该条件加回来。")
        scale = UNIT_SCALE.get(str(meta.get("native_level") or ""), 1.0)
        norm = vals / scale                          # 本币 → 归一单位（万本币）
        return np.isfinite(norm) & (norm > 0) & _compare(
            norm, str(field_name.get("op")), float(field_name["value"]))


def _snapshot_filter_mask(vals: Any, cols: Sequence[str],
                          filters: Mapping[str, Any], market: str
                          ) -> Optional[np.ndarray]:
    """单行快照上施加 `filters`（表达式树，递归 all/any/not；叶子只支持 `total_mv`）。

    单位换算：`normalize_filters` 已把阈值换成「万本币」（`FILTER_FIELDS[...]["native_level"]`），
    而板块池快照落盘的是**本币**（美元/港元/元）→ 这里按 `UNIT_SCALE[native_level]` 折回去再比。
    """
    if not filters:
        return np.ones(len(cols), dtype=bool)

    def _eval(node: Mapping[str, Any]) -> Optional[np.ndarray]:
        if "all" in node:
            acc = np.ones(len(cols), dtype=bool)
            for ch in node["all"]:
                acc &= _eval(ch)
            return acc
        if "any" in node:
            acc = np.zeros(len(cols), dtype=bool)
            for ch in node["any"]:
                acc |= _eval(ch)
            return acc
        if "not" in node:
            return ~_eval(node["not"])
        return _snapshot_leaf(vals, cols, node, market)

    return _eval(filters)


def _snapshot_list_dates(market: str, codes: Sequence[str]) -> Dict[str, Optional[str]]:
    """`{ts_code: 上市日 YYYYMMDD | None}`（读该市场清单的 `list_date` 列）。

    缺失分两类，处理不同（不静默）：
      · **整个清单缺 `list_date` 列**（老版本表）→ `SystemExit` + 重抓命令，否则
        `exclude_new_days` 会「看起来生效其实没生效」；
      · **个别标的缺上市日**（富途对几十年老股给 1970-01-01）→ 归为 None（调用方按老股保留），
        调用方负责计数并打印，口径写进 docstring / meta / 文档。
    """
    path = stock_list_path(market)
    if not os.path.exists(path):
        raise SystemExit(
            f"[pools] market={market} 需要全市场清单来判定次新，但文件不存在：{path}\n"
            f"  修复：python scripts/fetch.py {market}-stock-list")
    try:
        panel_df = pd.read_parquet(path)
    except Exception as e:                                  # noqa: BLE001
        raise SystemExit(f"[pools] 清单读取失败 {path}: {e}") from None
    if "list_date" not in panel_df.columns:
        raise SystemExit(
            f"[pools] market={market} 的清单缺 `list_date` 列（{path}）：\n"
            f"  `exclude_new_days` 在港美按「快照日 − 上市日」的自然日剔除，没有上市日就无法判定。\n"
            f"  修复：python scripts/fetch.py {market}-stock-list   # 重抓清单（含 list_date）")
    out: Dict[str, Optional[str]] = {}
    for code, ld in zip(panel_df["ts_code"].astype(str), panel_df["list_date"]):
        text = "" if ld is None else str(ld).strip()
        out[code] = text if (text and text.lower() not in ("none", "nan", "1970-01-01")) else None
    if not codes:
        return out
    return {stock_code: out.get(stock_code) for stock_code in codes}


def _load_snapshot_base(board: str, market: str) -> Optional[pd.DataFrame]:
    """读 us/hk 板块快照池；板块池文件缺失时**从全市场清单现场派生**（同一份市值）。

    为什么这样做（2026-11-11）：
      · `boards: [all]` 会展开到该市场全部板块，若某个板块在清单里没有成员，去读它的
        池文件必然「基础池缺失」；现场派生可由清单直接回答「有没有成员」；
      · 港股的板块池文件长期没建（`board_pools/hk_*.parquet` 不存在），但清单
        `meta/hk_stock_list.parquet` 已含 `board` + `market_cap` → 快照池本来就能现场派生。
    派生口径与 `build_base(market="us"|"hk")` 完全一致（`_base_from_stock_list`），
    因此不会出现「建了池文件」与「没建」两套名单。清单里一个成员都没有的板块仍跳过并打印原因。
    """
    path = base_pool_path(board)
    if os.path.exists(path):
        return load_base(board)
    try:
        panel = _base_from_stock_list(board, market)
    except SystemExit as e:
        # 只有「清单里没有该板块成员」才跳过；缺文件/缺列照样冒出去
        if "快照池为空" not in str(e):
            raise
        print(f"[pools] ⚠️ 跳过板块 {board}（{market} 清单里没有成员，从未建池）；"
              f"需要它请先跑 python scripts/fetch.py {market}-stock-list", flush=True)
        return None
    if panel is None or panel.empty:
        print(f"[pools] ⚠️ 跳过板块 {board}（{market} 清单里没有成员）；"
              f"需要它请先跑 python scripts/fetch.py {market}-stock-list", flush=True)
        return None
    print(f"[pools] 板块池文件缺失，改由清单现场派生快照：{board}"
          f"（{panel.shape[1]} 只，快照 {panel.index[-1]}）", flush=True)
    return panel


def _resolve_snapshot_pool(sp: dict, days: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:
    """美股/港股池解析：基础池是**单行快照宽表**（`board_pools/us_all.parquet` / `hk_*.parquet`）。

    与 A 股口径的差异（数据现实，不是实现缺失）：
      · **无逐日重选**：快照只有一天 → `topk` / `filters` 的「逐日」语义退化成「每天都一样」，
        调用方（`equity_candidates.build`）会把 `meta["snapshot_degraded"]` 置 True；
      · 无 ST（只存在于 A 股，`spec_dict` 置 False）；**次新三市场都支持**：
        us/hk 按「快照日 − 上市日」的**自然日**剔除（上市日来自清单 `list_date`，
        缺列即报错；个别老股缺上市日 → 按老股保留并计数）；
      · 上市/退市过滤由清单本身承担（清单只含当时在市的标的）；
      · 范围条件只支持**总市值**（快照只有 market_cap 一列），其它字段快速失败并给补数说明；
      · `topk` 按快照市值降序取前 K。
    """
    frames = [panel_path for panel_path in (_load_snapshot_base(b, sp["market"]) for b in sp["boards"])
              if panel_path is not None]
    if not frames:
        raise SystemExit(
            f"[pools] 板块池全不可用（market={sp['market']}，boards={sp['boards']}）："
            f"先跑 python scripts/fetch.py build --config <配置>")
    mv = pd.concat(frames, axis=1)
    mv = mv.loc[:, ~mv.columns.duplicated()]
    if mv.empty:
        return {}
    snap = str(mv.index[-1])
    row = mv.ffill().iloc[-1]
    vals = row.to_numpy(dtype="float64", na_value=np.nan)
    cols = [str(stock_code) for stock_code in row.index]
    mask = np.isfinite(vals) & (vals > 0)
    if sp.get("filters"):
        mask &= _snapshot_filter_mask(vals, cols, sp["filters"], sp["market"] or "")
    new_n = int(sp.get("exclude_new_days") or 0)
    if new_n:
        # 港美次新口径 = **自然日**（「快照日 − 上市日」< N 剔除）：板块池只有单日快照、
        # 没有逐日交易日序列，用自然日是唯一可审计的口径（A 股仍按交易日，见 `resolve_pool`）。
        lds = _snapshot_list_dates(sp.get("market") or "", cols)
        age_ok = np.zeros(len(cols), dtype=bool)
        n_unknown = 0
        for _j, _c in enumerate(cols):
            _ld = lds.get(_c)
            if _ld is None:
                n_unknown += 1
                age_ok[_j] = True          # 未知上市日 = 视为老股（保守保留），并计数
            else:
                age_ok[_j] = _natural_days(_ld, snap) >= new_n
        n_cut = int((mask & ~age_ok).sum())
        mask &= age_ok
        print(f"[pools] {sp.get('market')} exclude_new_days={new_n}（自然日口径，快照日 {snap}）："
              f"剔除 {n_cut} 只；上市日未知 {n_unknown} 只按老股保留", flush=True)
    if not mask.any():
        return {snap: []}
    row_positions = np.flatnonzero(mask)
    topk = sp.get("topk")                       # {field, n, order} 或 None
    if topk:
        _tf = str(topk.get("field") or "total_mv")
        if _tf != "total_mv":
            raise SystemExit(
                f"[pools] market={sp.get('market')} 的 topk.field={_tf!r} 不可用：\n"
                f"  该市场板块池是**单行清单快照**，只有总市值（total_mv）一列；\n"
                f"  两条路：① topk 也写 field: total_mv；② 先补该市场逐日估值/成交额数据。")
        _desc = str(topk.get("order") or "desc") != "asc"
        _keys = vals[row_positions]
        row_positions = row_positions[np.argsort(-_keys if _desc else _keys, kind="mergesort")][:int(topk["n"])]
    codes = sorted(cols[j] for j in row_positions)
    tag = "+".join(sp["boards"])
    if tag not in _SNAPSHOT_POOL_NOTICED:
        _SNAPSHOT_POOL_NOTICED.add(tag)
        cond = f"、{len(sp['filters'])} 条条件" if sp.get("filters") else ""
        cut = f"、topk={topk}" if topk else "、不截断"
        print(f"[pools] {tag} 为清单快照池（{snap}）：{len(codes)} 只（{cut.lstrip('、')}{cond}）；"
              f"逐日语义退化为「每天同一份名单」", flush=True)
    if days is None:
        return {snap: codes}
    want = [str(trade_date) for trade_date in days]
    return {trade_date: list(codes) for trade_date in want} if want else {snap: codes}


def resolve_pool(spec: Any, trade_days: Optional[Sequence[str]] = None,
                 stock_list: Optional[Dict[str, Any]] = None,
                 st_flags: Optional[Dict[str, Any]] = None,
                 days: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:
    """把「基础板块池 + 池逻辑」解析成名单 `{YYYYMMDD: [ts_code, ...]}`。

    **按市场分派**（板块名自带市场前缀，一个池只能属于一个市场）：
      · `cn_*`：逐日解析（下面 1~6 步），市场日历 = `trade_cal`；
      · `us_all` / `hk_*`：单行快照解析（见 `_resolve_snapshot_pool`），无 ST/次新/t-1 口径。

    A 股逐日逻辑（与旧 presets/select_day 口径逐条对齐）：
      1. boards 并集（一份或多份基础池按列合并）
      2. 上市/退市：stock_list 里缺失、`list_date > d`、`delist_date < d` 一律剔除
      3. ST：`st_flags` 区间内剔除（区间逻辑，不靠股票名匹配）
      4. 次新：**缺省不剔**（2026-11-01 用户决议，扩大选股范围）；显式写
         `exclude_new_days: N` 才剔除上市不足 N 个交易日的次新（交易日口径）
      5. 点-in-time：**恒 `t-1`**（上一交易日有市值才算合格成员，无前视；首日/缺数据兜底当日）。
         实验侧 `pool.point_in_time` 字段已于 2026-10-28 删除；`t0` 仅保留给
         `pool_core.PoolRule` 的内部路径（`universe` 数据集已于 2026-11-15 下线）。
      6. 门槛条件（2026-11-02）：`pool.filters` 逐条 AND，指标取 **t-1 及以前**（`_filter_mask`）；
         缺数据判不合格。默认池（小市值低流动指数）在这里被施加：
         流通市值 < 25 亿 且 近 60 日日均成交额 < 5000 万。
      7. **可选截断**（2026-11-11）：`topk` 非空时，在当日合格成员内按 **t-1 总市值**降序取前 K
         （同分按 ts_code 稳定；合格成员不足 K 时按实际数量取，不报错）。`topk=None` = 不截断，
         与 2026-11-11 之前逐位一致。
      8. 输出恒按 ts_code 升序（无论是否截断）。

    days 可限制只解析指定交易日（推理侧单日选股用；`t-1` 会额外带上前一交易日）。
    """
    sp = spec_dict(spec)
    if not sp["boards"]:
        raise SystemExit(f"[pools] pool.boards 为空：应写 {list(ALL_BOARDS)} 之一或其组合")
    if sp["market"] is None:
        raise SystemExit(
            f"[pools] pool.boards 跨市场混选 {list(sp['boards'])}：一个池只能属于一个市场")
    if sp["market"] == "us":
        return _resolve_us_daily_pool(sp, days)
    if sp["market"] != "cn":
        return _resolve_snapshot_pool(sp, days)
    if sp["point_in_time"] not in ("t-1", "t0"):
        raise SystemExit(f"[pools] point_in_time 非法: {sp['point_in_time']!r}（应为 t-1 / t0）")

    trade_days = [str(trade_date) for trade_date in (trade_days or load_json(config.TRADE_CAL, []))]
    if not trade_days:
        raise SystemExit("[pools] trade_cal 为空")
    gidx = {trade_date: i for i, trade_date in enumerate(trade_days)}
    sp["end"] = resolve_end(sp["end"], trade_days)      # now/null/超末端 → 数据末端

    # 逐日窗口：先按 start/end 截，再按 days 收窄（含 t-1 所需的前一交易日）
    # ⚠️ `days` 路径下 t-1 上下文那一日**不受 start 下界约束**：池起点首日（如 20170103）的
    #    t-1（20161230）虽早于 start，仍须参与 `prev` 计算；否则首日退化成「兜底当日」，
    #    当日无估值的票被误剔。2026-11-23 实测：20170103 基准池 201 只、候选池 200 只，
    #    唯一差异 002738.SZ（当日 circ_mv 为空、t-1 有值）。输出仍严格按 start 过滤。
    win = [trade_date for trade_date in trade_days if sp["start"] <= trade_date <= sp["end"]]
    if days is not None:
        want = {str(trade_date) for trade_date in days}
        pos = [i for i, trade_date in enumerate(trade_days) if trade_date in want]
        if not pos:
            return {}
        lo = max(0, min(pos) - 1) if sp["point_in_time"] == "t-1" else min(pos)
        hi = max(pos)
        win = [trade_date for trade_date in trade_days[lo:hi + 1] if trade_date <= sp["end"]]
    if not win:
        return {}

    # ---- 池最小成员守卫（2026-11-13 通用化）----
    # 守卫是**池定义的一部分**（`pool.guard = {min_members, relax}`，来自自建指数 yaml），
    # 不再靠「策略池恰好等于 smallFreeCapLiq」触发。选级逻辑走 `equity_candidates/pool_guard.py`
    # （与基准指数侧 `benchmark/custom/guard.py` 同一份），本模块只负责求掩码与施加。
    frames = [load_base(b) for b in sp["boards"]]
    mv = pd.concat(frames, axis=1)
    mv = mv.loc[:, ~mv.columns.duplicated()].reindex(index=win, columns=sorted(mv.columns))
    cols = [str(stock_code) for stock_code in mv.columns]
    vals = mv.to_numpy(dtype="float32", na_value=np.nan)
    n, n_columns = vals.shape

    # 上一交易日的排序值（t-1）；整行为空时回落当日（与旧实现一致）
    prev = np.full_like(vals, np.nan)
    prev[1:] = vals[:-1]
    use_prev = sp["point_in_time"] == "t-1"

    stock_list = dict(stock_list) if stock_list is not None else dict(load_json(config.STOCK_LIST, {}) or {})
    st_flags = dict(st_flags) if st_flags is not None else dict(load_json(config.ST_FLAGS, {}) or {})
    day_ints = np.array([int(trade_date) for trade_date in win], dtype="int64")
    st_mask = st_matrix(cols, day_ints, st_flags) if (sp["exclude_st"] and st_flags) else None
    # 门槛条件（AND，t-1 口径）：掩码与 `win` 对齐；宽表不可用时硬报错（不静默放行）
    f_mask = _filter_mask(sp["filters"], win, cols, sp["point_in_time"]) if sp["filters"] else None
    if sp["filters"] and f_mask is None:
        raise SystemExit(
            f"[pools] pool.filters 无法施加：{filter_report(sp['filters'], sp['market'] or 'cn')}\n"
            f"  条件依赖 宽表分片 的 "
            f"{sorted({FILTER_FIELDS[field_name['field']]['table'] for field_name in sp['filters']})} 宽表，读不到。\n"
            f"  修复：python scripts/fetch.py fetch-data --task kline\n"
            f"  不想用门槛条件请显式写 filters: []（空列表 = 只按板块并集/ST/次新过滤）")

    has_info = np.ones(n_columns, dtype=bool)
    ld_i = np.zeros(n_columns, dtype="int64")          # 上市日（0=未知）
    dd_i = np.zeros(n_columns, dtype="int64")          # 退市日（0=未退市）
    ld_pos = np.full(n_columns, -1, dtype="int64")     # 上市日在 trade_days 的下标（-1=未知/不在日历）
    if stock_list:
        for j, stock_code in enumerate(cols):
            info = stock_list.get(stock_code)
            if not isinstance(info, dict):
                has_info[j] = False
                continue
            ld = str(info.get("list_date") or "")
            dd = str(info.get("delist_date") or "")
            if ld:
                try:
                    ld_i[j] = int(ld)
                    ld_pos[j] = gidx.get(ld, -1)
                except ValueError:
                    pass
            if dd:
                try:
                    dd_i[j] = int(dd)
                except ValueError:
                    pass
    new_n = sp["exclude_new_days"]
    new_n = int(new_n) if new_n else 0

    # ---- 合格候选（**不含门槛条件**）一次性算成 (T×N) bool ----
    # 守卫的「逐级计数」与「最终施加」必须用同一份资格掩码，否则会出现
    # 「计数按 A 口径、成员按 B 口径」这种最难查的漂移。主循环因此只做 `base[i] & 条件掩码`。
    base = np.zeros((n, n_columns), dtype=bool)
    for i, trade_date in enumerate(win):
        di = day_ints[i]
        srow = prev[i] if use_prev else vals[i]
        if use_prev and not np.isfinite(srow).any():      # 首日或前一交易日无估值 → 兜底当日
            srow = vals[i]
        row = np.isfinite(srow) & (srow > 0)
        if stock_list:
            date_i = gidx.get(trade_date, -1)
            row &= has_info
            row &= (ld_i == 0) | (ld_i <= di)
            row &= (dd_i == 0) | (dd_i >= di)
            if new_n and date_i >= 0:
                row &= (ld_pos < 0) | ((date_i - ld_pos) >= new_n)
        if st_mask is not None:
            row &= ~st_mask[i]
        base[i] = row

    # ---- 池最小成员守卫：逐日选级（第一个「成员数 ≥ min_members」的级，命中即停）----
    guard = sp.get("guard")
    use_guard = bool(guard) and guard_on(guard) and sp["point_in_time"] == "t-1"
    rung_of: Optional[np.ndarray] = None
    if use_guard:
        n_rung = len(guard.get("relax") or []) + 1
        counts = np.zeros((n_rung, n), dtype="int64")
        counts[0] = (base & f_mask).sum(axis=1) if f_mask is not None else base.sum(axis=1)
        for k in range(1, n_rung):
            _fm = _filter_mask(rung_filters(sp["filters"], guard, k), win, cols,
                               sp["point_in_time"])
            counts[k] = (base & _fm).sum(axis=1)
        rung_of = choose_rungs(counts, int(guard["min_members"]))
        _rep = guard_summary(win, rung_of, n_rung, counts[0],
                             counts[rung_of, np.arange(n)], int(guard["min_members"]), guard)
        _notice = (str(sp.get("collection") or ""), int(guard["min_members"]))
        if _notice not in _GUARD_NOTICED:
            _GUARD_NOTICED.add(_notice)
            print(f"[pools] 池最小成员守卫：{_rep['n_relaxed_days']}/{n} 天触发放宽"
                  f"（min_members={_rep['min_members']}，{n_rung - 1} 级阶梯），成员数 "
                  f"{_rep['size_before']['median']}(中位) → {_rep['size_after']['median']}，"
                  f"最小 {_rep['size_before']['min']} → {_rep['size_after']['min']}", flush=True)

    # 级掩码惰性构建（同一窗口内实际用到的级通常 1~3 个；上限 3 张，避免 11×20MB 常驻）
    _rung_cache: Dict[int, np.ndarray] = {}

    def _rung_mask(k: int) -> np.ndarray:
        hit = _rung_cache.get(k)
        if hit is None:
            if len(_rung_cache) >= 3:
                _rung_cache.pop(next(iter(_rung_cache)))
            hit = _filter_mask(rung_filters(sp["filters"], guard, k), win, cols,
                               sp["point_in_time"])
            _rung_cache[k] = hit
        return hit

    out: Dict[str, List[str]] = {}
    topk = sp.get("topk")                       # {field, n, order} 或 None
    tk_n = int(topk["n"]) if topk else 0
    tk_desc = str(topk.get("order") or "desc") != "asc" if topk else True
    tk_field = str(topk.get("field") or "total_mv") if topk else "total_mv"
    # 排序值矩阵：total_mv 直接用板块池宽表（`vals`，已按 t-1 取 `srow`）；
    # 其它字段从对应面板取（`_metric_panel` 自带 t-1 lag），缺表直接报错。
    kv = None
    if tk_n and tk_field != "total_mv":
        _meta = FILTER_FIELDS.get(tk_field) or {}
        _panel = _metric_panel(_meta.get("table", ""), int(topk.get("window") or 0), 1)
        if _panel is None:
            raise SystemExit(
                f"[pools] topk.field={tk_field} 无法排序：宽表 {_meta.get('table')!r} 读不到。\n"
                f"  修复：python scripts/fetch.py fetch-data --task kline（或改用 field: total_mv）")
        kv = _panel.reindex(index=win, columns=cols).to_numpy(dtype="float32", na_value=np.nan)
    if tk_n and (tk_n, tk_field, tk_desc) not in _TOPK_NOTICED:
        _TOPK_NOTICED.add((tk_n, tk_field, tk_desc))
        print(f"[pools] topk={tk_n}（按 t-1 {tk_field} {'降序' if tk_desc else '升序'}、逐日重算；"
              f"当日合格成员不足 {tk_n} 时按实际数量取）", flush=True)
    for i, trade_date in enumerate(win):
        if trade_date < sp["start"]:                     # t-1 上下文日（仅参与计算），不进输出
            continue
        srow = prev[i] if use_prev else vals[i]
        if use_prev and not np.isfinite(srow).any():     # 首日或前一交易日无估值 → 兜底当日
            srow = vals[i]
        mask = base[i].copy()
        if rung_of is not None:
            k = int(rung_of[i])
            if k and sp["filters"]:
                mask &= _rung_mask(k)[i]
            elif f_mask is not None:
                mask &= f_mask[i]
        elif f_mask is not None:
            mask &= f_mask[i]
        if not mask.any():
            out[trade_date] = []
            continue
        sel = np.flatnonzero(mask)                       # cols 已 sorted → 索引升序 = ts_code 升序
        if tk_n:
            # 按指定指标的 t-1 值排序取前 N；mergesort 保证同分按 ts_code（列序）稳定
            _row = kv[i] if kv is not None else srow
            _keys = _row[sel]
            _order = np.argsort(-_keys if tk_desc else _keys, kind="mergesort")
            sel = sel[_order][:tk_n]
            sel = np.sort(sel)                           # 输出仍按 ts_code 升序（既有契约）
        out[trade_date] = [cols[j] for j in sel]
    return out


# ============================================================================= #
# 四、universe（按市场）与辅助
# ============================================================================= #
# ============================================================================= #
# 四、板块口径门面（2026-11-15：universe 下线后的唯一上界来源）
# ============================================================================= #
def _boards_in_market(market: str,
                      boards: Optional[Sequence[str]] = None
                      ) -> Tuple[str, ...]:
    """把 `boards` 归一到本市场（全局名或短名皆收）。

    `boards` 为空 = **该市场已建成的基础板块池**（`meta/board_pools/<board>.parquet` 存在的
    那几个，升序）。为什么不写死「市场全部板块」：A 股的 `cn_star`/`cn_bj` 池默认不建
    （策略只声明 `[main, gem]`），写死会在纯库调用（冒烟/报告）时因缺文件硬失败。
    """
    market_key = str(market).strip().lower()
    if market_key not in MARKETS:
        raise SystemExit(f"[pools] 未知市场 {market!r}（可选 {list(MARKETS)}）")
    if boards:
        try:
            bl = normalize_boards(tuple(boards))
        except SystemExit:
            from data.contract.board import normalize_boards_in   # noqa: PLC0415

            bl = normalize_boards_in(market_key, tuple(boards))
        bad = [b for b in bl if market_of_boards([b]) != market_key]
        if bad:
            raise SystemExit(f"[pools] 板块 {bad} 不属于 market={market_key}：一个池只服务一个市场")
        return tuple(bl)
    built = tuple(b for b in MARKET_BOARDS[market_key]
                  if os.path.exists(os.path.join(config.BOARD_POOL_DIR, f"{b}.parquet")))
    if not built:
        raise SystemExit(
            f"[pools] {market_key} 没有任何基础板块池（{config.BOARD_POOL_DIR}）：先跑 "
            f"`python scripts/fetch.py build --boards ... --config <策略配置>`")
    return built


def board_union_codes(market: str = "cn",
                      boards: Optional[Sequence[str]] = None) -> List[str]:
    """声明板块的**成员并集**（= 基础板块池列的并集，sorted ts_code）。

    这是 `universe` 下线后「抓数 / 因子面板上界」的唯一门面：
    universe 是第四份名单，而板块池本身就是「池的筛选输入域」，两者取其一即可。
    `boards=None` = 该市场已建成的全部板块池（手工全量路径）。
    """
    codes: set = set()
    for b in _boards_in_market(market, boards):
        codes |= {str(stock_code) for stock_code in load_base(b).columns}
    return sorted(codes)


def board_pool_days(market: str = "cn",
                    boards: Optional[Sequence[str]] = None) -> List[str]:
    """基础板块池的**交易日轴**（各板池 index 并集，升序）。

    供因子面板日轴 / `build_pool_mask` 使用：这些地方过去拿 `universe_cn` 的键当
    日轴，现在直接用板池自己的 index（同一批文件，少读一份大名单）。
    """
    days: set = set()
    for b in _boards_in_market(market, boards):
        days |= set(base_days(b))
    return sorted(days)


def base_paths_of(spec: Any) -> Dict[str, str]:
    """spec 涉及的基础池文件路径（相对 data/，写进 predict.yaml 的快照）。"""
    sp = spec_dict(spec)
    out = {}
    for b in sp["boards"]:
        out[b] = os.path.relpath(base_pool_path(b), config.DATA).replace(os.sep, "/")
    return out


__all__ = [
    "DAILY_REFRESH_BOARDS", "BOARD_INCEPTION",
    "MARKET_BOARDS", "MARKETS", "ALL_BOARDS",
    # 池门槛条件（2026-11-02）：配置层 `pool.filters`
    # 市场本币单位表（2026-11-03）：cn 元 / us 美元 / hk 港元
    "MARKET_CURRENCY", "UNIT_SCALE", "units_of", "market_units",
    "FILTER_FIELDS", "FILTER_OPS", "normalize_filters", "filter_text", "filter_report",
    # 表达式树 → 叶子元组（2026-11-12：`filters` 已是树，取扁平条件统一走这一份）
    "filters_flat", "flatten_all",
    "base_pool_path", "base_report_path", "load_base", "save_base", "build_base",
    "build_base_report", "build_all", "empty_days", "latest_mv_day", "mv_days", "base_days",
    "stock_list_path",
    "spec_dict", "pool_slug", "pool_label", "resolve_pool",
    # 门槛面板缓存（2026-11-24）：抓数写盘后清一次；池为空时用覆盖判定区分「数据未到」
    "clear_metric_cache", "filter_coverage",
    "board_union_codes", "board_pool_days", "base_paths_of",
]
