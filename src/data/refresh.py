# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/refresh.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：编排 cn / hk / us 三市场的采集模块，本身不落新数据集）

refresh：**按市场、按需的增量抓数编排**（数据层唯一编排点）。

为什么需要它（2026-11-02 从根 `predict.py` 下沉）：
  抓数脚本表原先内联在推理入口里，只有 A 股五步、非 A 股板块只打印一句「请另行跑脚本」。
  这既让推理入口知道「哪个脚本抓哪个市场」，也让港美股永远进不了每日链路。现在把
  「哪个市场跑哪些步骤」收敛到本模块一处，推理侧只表达「我需要哪些板块 / 哪些代码」。

**职责边界（2026-11-11 用户决议）**：本模块只编排「**下载 / 派生 / 校验**」步骤。
股票集合（全市场名单 `universe`、基础板块池 `pools`）**不在这里**——它们由
`equity_candidates.fetch.ingest` 生成、在外部拼进步骤表（顺序约束：universe / pools 必须在
`kline` 之前）。本模块**不 import 也不引用**任何股票集合模块，连步骤字符串都不出现。

三个市场、各自的数据步骤（`plan()` 的真身，顺序即执行顺序）：

  cn（A 股）—— 模块名 = 数据集（2026-11-12 统一命名，函数名保持描述性）
    1. `tushare.meta.fetch_meta()`             股票清单 / 交易日历 / 历史名称 / ST 标记
    2. `tushare.fama.fetch_fama(task="rf")`    无风险利率（Shibor 1M 日化）
    3. `tushare.valuation.fetch_mv()`          估值 6 列（写穿宽表 + 按票 raw）
       ── 外部注入：`universe` → `pools`（`equity_candidates.fetch.ingest`）──
    4. `tushare.kline.fetch_kline(codes=…)`    日线 raw/hfq/复权因子
    5. `benchmark.custom.build.build_benchmark(name=<策略基准>)`   自建基准池（择时闸门对象；
       指数名由 `plan(benches=...)` 传入，未声明时缺省 `smallFreeCapLiq`）
    6. `store.ret_panel.refresh_daily()`       全市场日收益宽表
    7. `tushare.index_daily.fetch_benchmark_index()`   基准指数日线（增量补段）
    8. `tushare.fundamental.fetch_fundamental(codes=…, only_missing=True)`  财务四表
    9. `tushare.capital_flow.fetch_capital_flow(codes=…)`   资金行为三件套
   10. `tushare.futures_basis.fetch_basis()`   股指期货当月合约基差
   11. `store.status.refresh_daily()`          行情状态位掩码
   12. `store.wide_verify.refresh_daily()`     宽表收口（年度翻篇 + 每日增量校验）
   13. `freshness.verify.verify_data(live_codes=…)`  数据体检（**目前只有 A 股有**，见下「显式缺口」）

  hk（港股）
    1. `futu.hk_stock_list.fetch_hk_stock_list()`   清单快照（板块真身，覆盖写；需 FutuOpenD）
       ── 外部注入：`universe` → `pools`（见 `equity_candidates.fetch.ingest`）──
    2. `futu.hk_kline.fetch_hk_kline(codes=…)`      日线 raw/hfq/adj（存在即跳过 + 额度感知）

  us（美股）
    1. `futu.us_stock_list.fetch_us_stock_list()`   清单快照（板块真身，覆盖写；需 FutuOpenD）
       ── 外部注入：`universe` → `pools`（见 `equity_candidates.fetch.ingest`）──
    2. `us_kline_router.fetch_kline(what="raw,hfq")`  日线 raw + hfq（跨源门面：源就绪探针 →
       新浪/东财选源；本步**不等待**发布，等待只发生在每日推理链路里）
    3. `futu.us_kline.fetch_us_kline(adjust="adj")`   复权因子（`get_rehab` 不消耗额度）
    4. `us_shard.sync_us_shards()`          按票目录 → `us_daily` 分片（增量归并）

**步骤表从注册表解析（2026-11-12）**：上面的 `F_*` 常量一律写成
`sources_registry.spec("<数据集 id>")`（如 `spec("kline/cn_daily")`），模块路径不再手写在编排层——
新增源/改文件名只动 `data/sources/dataset_registry.py` 一处，漏登记由 `registry.validate()` 与
`scripts/smoke.py` 第 21 项拦下。

**按需而非常量日更**：`plan()` 的输入就是需求本身——`boards` 决定跑哪些市场的哪些板块池
（由外部池步骤消费），`codes` 决定按票采集抓哪些票（cn 的 kline / fundamental / capital_flow，
港美日线）。不传范围就直接报错，不存在「悄悄抓全市场」的缺省行为；`markets=` 是唯一例外
（= 该市场全部板块，手工补数用，命令行对应 `python scripts/fetch.py universe --market xxx`）。

**增量口径留在各采集模块内**（本模块不做断点判断）：日线/估值/板块池是「按最后已存日补段」，
清单/名单是快照覆盖写，港美日线是「存在即跳过 + refresh 覆盖」——细节见各模块小节与台账。

**进程内调用（2026-11-02 去 subprocess）**：步骤由 `"包.模块:函数"` 字符串在**执行时**懒 import，
调用其 `run(**kwargs)`。这样：
  · 不再有「脚本路径写错 → CPython 退出码 2 被误判成取数锁」的静默降级（2026-11-01 踩过）；
  · 省掉每步一次解释器冷启动（要重新 import pandas / torch）；
  · **代价**：单步没有子进程超时保护，某一步卡住会卡住整条链路（原先 `index/sources.py` 的
    `FETCH_TIMEOUT` 在这个路径上没有等价物）——这是刻意的取舍，不做静默降级：卡住就是卡住，
    由 systemd timer 的 `TimeoutStartSec` 兜底。

**收盘守卫（2026-11-09 用户规则）**：`refresh()` 在**执行前**逐市场过
`data/freshness/session.py::guard`——该市场此刻仍在交易时段就 `SystemExit`（硬失败，
不静默跳过），因为盘中的半根 bar 一旦写进日线，后续因子/回测/信号全部带错且事后看不出来。
`plan()` / `print_plan()` **不拦**（纯函数，不执行、不写盘）。口径真身
`config/data/session.yaml`；盘中只补历史缺口的例外走 `QUANT_ALLOW_INTRADAY_FETCH=1`。

**接口分层（2026-11-12）**：步骤表里每一步带 `key`（`data.sources.dataset_registry` 的 key，如
`tushare.kline` / `cross.us_kline_router`）：
  · `key` 非空 → 走 `sources/guard.run_entry`（取数锁 / 收盘守卫 / 退市与失败冷却过滤 /
    参数与注册表一致性校验都在那一层，本模块不再各步手写）；
  · 懒抓步骤（`key` 非空且步名 ∈ `WEEKLY_ONLY_STEPS`）→ 走 `sources/modes.lazy`
    （四道闸判定 + **成功后自己写水位**；本模块不再代写，避免两处都写把
    `last_fetch_day` 提前推进）；
  · `key` 为空 → 纯本地派生或跨层步骤（基准池 / 收益宽表 / 状态位 / 宽表收口 / 数据体检 /
    universe·pools 池步骤），仍走 `_impl()` 直接调用，行为与改造前逐位一致。
`WEEKLY_ONLY_STEPS` 由 registry 的 `mode == "lazy"` 推导（新增懒抓数据集只改注册表一处）。

**编排层持锁（2026-11-12）**：`run_steps` 开头 acquire 一次且不释放（进程退出由 atexit 兜底）。
否则 `guard.run_entry` 每步 acquire/release 会在**步骤之间真的解锁**，别的进程能插进来
写同一批文件——这正是这把锁要防的事故。

**严格区间（2026-11-11 用户规则 / 2026-11-13 去市场硬编码）**：`plan(window=...)` /
`refresh(window=...)` 给定时，把 `start` / `end` 注入**该数据集已登记 start/end** 的步骤
（判据 `_accepts_window`：查 `dataset_registry` 的 `params ∪ extra`，不再按市场写
`_WINDOW_STEPS`），本地派生只认 `_LOCAL_WINDOW_STEPS`（`bench_pools` / `ret`）；
**其余步骤逐个打印「不按窗口」的原因**（`WINDOW_UNSUPPORTED`）——不允许静默消失。
`window=None` 时行为与改造前逐位一致，线上每日链路（`predict.py`）走的就是这条。
区间由 `data/requirements.config_spec()` 从**策略配置**推导（`scripts/fetch.py build --config …`）。
外部注入的 `universe` / `pools` 两步**同样按窗口处理**，但它们的窗口语义在
`equity_candidates/fetch/plan.py` 里声明（本模块不认识那两步）。

**失败与并发语义**：
  · 取数锁被占用 → 步骤抛 `data.store._data_lock.DataLockBusy`（`exit_code = 2`）→
    跳过**该市场**剩余步骤、复用已落盘数据（`skipped_markets`）；
  · 其它异常 / 非 0 返回 = 硬失败 → 停止后续步骤并把结构化失败回传给调用方
    （`predict.py` 发告警邮件后中止）。

**显式缺口（不静默降级）**：`data/freshness/verify.py` 的检查项（universe_cn 期数、cn_* 板块池时效、
raw_kline 覆盖、OHLC/停牌/复权校验）**只覆盖 A 股**；港股/美股的步骤表里没有体检步——
不是忘了加，是脚本本身还不支持，补齐要先改该模块再回填本表。

本模块只 import `contract.board`（市场口径）与 `store.config`（工作区路径），
**不 import 任何 `equity_candidates` / `equity_selection` 模块**（抓数名单由调用方以
`codes=` 传入；未传时采数函数按 `data/scope.py::self_upper_bound` 兜底并打印口径）。

用法：
  # 库调用（唯一正式入口：`predict.py` 就这么调）
  from data import refresh
  steps = refresh.plan(boards=("cn_main", "cn_gem"))
  res = refresh.refresh(boards=("cn_main", "cn_gem"), codes=("600519.SH",))

  # 只看计划（不联网、不写盘）——上线核对 / 排查「今天到底会抓什么」
  python scripts/predict_replay.py --list

  # 手工补数：单市场 / 单标的
  python scripts/fetch.py universe --market hk
  python scripts/fetch.py hk-kline --codes 00700.HK
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.contract import board as board_mod  # noqa: E402
from data.sources import dataset_registry as sources_registry  # noqa: E402
from data.sources.fetch_contract import FetchResult  # noqa: E402
from data.store import paths as config  # noqa: E402

WORKSPACE = config.WORKSPACE

#: 步骤实现（`包.模块:功能函数`）。**执行时才 import**，避免 refresh 一被 import 就拉起 futu/pandas。
#: 这里指向的是**功能函数**（不是入口壳）：参数缺省值写在函数签名里，步骤表只传「这一步特殊的东西」。
#: 无风险利率（Shibor 1M 日化 → `data/macroeconomic/risk_free.parquet`，宏观诊断工具的输入）。
#: 2026-11-04 起进每日链路：此前只在手工 `scripts/fetch.py fama --task rf` 里刷，
#: 实测断更 10 个月（2026-01-06 → 2026-10）而无人察觉。
#: 数据体检（新鲜度与一致性）：名单覆盖 / 日线覆盖 / OHLC / 停牌缺失 / 复权因子连续性。
#: 2026-11-11 随 `src/data/` 职责收窄迁到 `data/freshness/`，且不再依赖股票集合包。
#: 资金行为三件套（2026-11-05）：增量口径保证日常只补「最新一个交易日」，
#: 首次全量约 27 分钟/个日频集（见 `tushare/capital_flow.py` docstring）。
#: 财务四表（2026-11-07 进每日链路）：**只补「连文件都没有」的股票**。
#: 全量字段校验是 4900 只 × 1.5s ≈ 2 小时，属手工动作；日常只需把新股/新进池的补进来
#: （实测缺口 112 只，约 3 分钟）。之前的静态清单 `union_codes` 让这批股票永远补不到，
#: 直接表现为质量因子（`f_f_score` 等要求分项全齐）在池内缺失 11.7%。
#: 基准指数日线（2026-11-08 进链路）：沪深300 / 中证500 / 中证1000 / 中证2000，**增量补段**。
#: 此前只在手工 `scripts/fetch.py index --codes ...` 里刷，实测 zz500 / zz2000 停在
#: 20261023 而沪深300 在 20261106——基准之间参差 4 个交易日，超额收益最后一段失真。
#: 港股指数三件套（2026-11-18 进链路）：`method: index` 九档的载体与估值输入。
#: 与 futu 的港股**个股**链路完全独立（不同源、不同目录），任一条失败不影响另一条。
F_HK_INDEX = sources_registry.spec("kline/hk_index_daily")
F_HK_INDEX_PE = sources_registry.spec("valuation/hk_index_pe_ttm")
F_HK_INDEX_PE_M = sources_registry.spec("valuation/hk_index_pe_monthly")
#: 自建指数成分池（`smallFreeCapLiq` + 其模拟 ETF，逐日成分；2026-11-08 进链路）。
#: **线上择时闸门的对象**：`strategy.timing_bench: smallFreeCapLiq` 要按当日成分算等权净值，
#: 池文件停在旧日期 → 当日无成分 → 闸门按 `default_pos` 满仓，静默失效。
#: ⚠️ 这是 `data/` 唯一的反向懒调用（`index` 是基准中立层，它 import `equity_candidates` 取池口径）：
#: 编排层用字符串懒 import，模块加载期不产生环；除 `build_benchmark` 外不碰任何指数逻辑。
#: 全市场日收益宽表（自建指数净值 / 择时闸门的分母；2026-11-08 进链路）。
#: 此前只在手工维护入口里重建（现为 `scripts/fetch.py build --panel ret`），实测断更 6 个交易日而闸门静默失效。
#: 宽表分片收口（2026-11-09 进链路）：年度翻篇守卫 + 每日增量校验 + 三层索引刷新。
#: 宽表升格为**唯一行情存储形态**后，「写进去了」不等于「写对了」——`append_wide` 只保证
#: 追加语义（幂等/零写/扩列），不保证「当日估值真到了市值表」「状态表与行情同轴」
#: 「后复权与复权因子对得上」。这些只能靠一条每天都跑的校验收口，否则出问题的表现是
#: 「池子空了、信号错了」而不是「任务失败」。失败返回非 0 → 编排层停链路。
#: 状态位掩码每日回算（2026-11-09 补进链路）：**此前只有迁移时算过一次**，导致新交易日的
#: `status` 全是 UNKNOWN(-1) → `wide_store` 的「状态不变量」检查会报大比例未知、建池 ST 判定
#: 退化成区间展开。它必须排在 `kline` 之后（依赖当日有 bar 的事实）、`wide_store` 之前。
#: 股指期货当月合约基差（2026-11-08 进链路）：未到期合约增量、已到期合约走缓存。
#: 此前 `contract_daily` 是「文件存在即跳过」，在用合约的 bar 永久冻结——实测 IF/IC/IH
#: 基差最后有效日停在 20261023（IM 因合约较新才到 20261028）。
#: **周频步骤**（2026-11-09 拆出）：服务的是因子库的财务质量 / 资金行为 / 期货基差因子，
#: 线上唯一策略（`small_cap_total_mv` 单因子）**一个都不读**，而它们每天要花 6~7 分钟做全量对账
#: （实测 2026-11-08：`fundamental` 0 更新、`capital_flow` 读 1GB 年文件 0 新增、
#: `futures` 遍历 541 个合约）。2026-11-09 起改由**每日链路内的懒步**跑（`data/freshness/lazy.py`，
#: `python scripts/fetch.py refresh --boards cn_main,cn_gem --weekly`）。
#:
#: 2026-11-12 起**由注册表推导**（`data.sources.dataset_registry` 里 `mode == "lazy"` 的 `lazy_step`）：
#: 新增一个低频懒抓数据集只需在注册表登记 `mode=lazy` + `lazy_step`，本常量自动跟上，
#: 不再出现「注册表加了懒抓、refresh 的周频清单忘了加」这种两处不一致。
def _lazy_step_names() -> Tuple[str, ...]:
    """懒抓步骤名（真身 = registry 的 `mode == "lazy"` 条目）。"""
    from data.sources import dataset_registry as registry

    names = {e.lazy_step for e in registry.ENTRIES if e.mode == "lazy" and e.lazy_step}
    order = ("fundamental", "capital_flow", "futures")     # 只决定打印顺序，不参与判定
    return tuple([step_name for step_name in order if step_name in names] + sorted(names - set(order)))


WEEKLY_ONLY_STEPS = _lazy_step_names()

#: **不参与裁剪的步骤**（2026-11-25）：`needs`（按线上策略引用推导）里没有也必须每天跑。
#:
#: 为什么 `index` 必须豁免：沪深300 收盘价（`kline/ashare_daily_index/index_300.parquet`）
#: 是因子面板 `beta_252d` / `idio_vol_60` 的 `mkt_ret` **唯一来源**，也是回测基准与择时的分母。
#: 它不会出现在「策略引用」里（线上策略只读 small_cap / 换手 / 研发这类因子），于是被裁掉后
#: 指数末端会**静默冻结**——实测 2026-11-25：指数停在 20261120、个股已到 20261124，
#: 依赖它的面板尾部只能写成整行空，smoke 第 20 项长期报红，而抓数链路没有任何一步告警。
#: 代价是每天多 6 只指数的**增量**抓取（从 `last+1` 起抓，秒级），与省下的时间不成比例。
UNCUT_STEPS: frozenset = frozenset({"index"})

#: **本地派生步骤**里支持严格区间（start/end）的（2026-11-13 去市场硬编码）。
#:
#: 注册表内的取数步骤（`step.key` 非空）能否吃 `start`/`end` **一律查注册表**
#: （`SourceEntry.params ∪ extra`），不再按市场写 `_WINDOW_STEPS`；
#: 这里只列不在注册表里的本地步骤（基准池 / 收益宽表）。
_LOCAL_WINDOW_STEPS: frozenset = frozenset({"bench_pools", "ret"})

#: 收到窗口但**不支持**的步骤 → 原因（打印用；新增步骤时要么支持窗口、要么登记在这里）。
#:
#: 2026-11-13 起判据不再是「按市场」，而是「该步骤对应的数据集有没有登记 start/end」
#: （`_accepts_window`）。本表只补充「为什么这一步本来就没有区间概念」的人读原因。
WINDOW_UNSUPPORTED: Dict[str, str] = {
    "meta": "股票清单/交易日历/ST 标记是全局快照，没有区间概念",
    "rf": "无风险利率是宏观序列（Shibor 全历史）",
    "stock_list": "清单是覆盖写快照",
    "kline_raw_hfq": "该数据集未登记 start/end（采集按「存在即跳过」）",
    "kline_adj": "该数据集未登记 start/end（采集按「存在即跳过」）",
    "kline": "该数据集未登记 start/end（采集按「存在即跳过」）",
    "us_shard_sync": "按票目录 → 分片归并（幂等，不涉及区间）",
    "status": "行情状态位按最近 N 天回算，与策略区间无关",
    "wide_store": "宽表收口是自洽校验（只读）",
    "verify": "数据体检只读",
    "universe": "全市场名单是逐日快照（面板列定义），不按策略区间裁剪",
}


#: 步骤名 → 需求词（`data/requirements.py` 的 `INPUT_TO_STEPS` 口径）。
#: 港美日线在步骤表里按**落盘口径**命名（`kline_raw_hfq` / `kline_adj`；港股那步叫 `kline`），
#: 而策略因子声明只写 `kline`：不做这个别名，多策略同时在线时合并 needs 只含 `kline`，
#: 美股的 raw+hfq / 复权因子两步会被整体裁掉（行情不更新，且不报错）。
_STEP_NEEDS_ALIAS: Dict[str, str] = {
    "kline_raw_hfq": "kline",
    "kline_adj": "kline",
}


def _base_step_name(name: str) -> str:
    """步骤名 → 基础名（去掉 `:指数名` 与 `#批次` 后缀，供 `needs` 裁剪匹配）。"""
    return str(name or "").split(":")[0].split("#")[0]


def _needs_key(name: str) -> str:
    """步骤名 → `needs` 词（先剥后缀，再按 `_STEP_NEEDS_ALIAS` 归一）。"""
    base = _base_step_name(name)
    return _STEP_NEEDS_ALIAS.get(base, base)


def _window_pair(window: Any) -> Optional[Tuple[str, str]]:
    """窗口入参归一：`(start, end)` 元组 或 带 `.start/.end` 的 `ConfigSpec`。"""
    if window is None:
        return None
    if isinstance(window, (tuple, list)) and len(window) == 2:
        start_text, e = str(window[0] or ""), str(window[1] or "")
    else:
        start_text = str(getattr(window, "start", "") or "")
        e = str(getattr(window, "end", "") or "")
    if not start_text or not e:
        raise SystemExit(f"[refresh] window 非法：{window!r}（需 start/end 都为 YYYYMMDD）")
    return start_text, e


def apply_window(steps: Sequence["Step"], window: Any, *,
                 supported: Iterable[str],
                 unsupported: Optional[Dict[str, str]] = None,
                 tag: str = "[refresh]") -> List["Step"]:
    """把 window 的 `start`/`end` 注入 `supported` 里的步骤名；其余**逐个打印**（不静默）。

    对外公开是为了「窗口语义只有一份实现」：外部编排（`equity_candidates.fetch.ingest`）
    注入自己的步骤时也调它，而不是抄一遍这段逻辑。
    """
    pair = _window_pair(window)
    if pair is None:
        return list(steps)
    start, end = pair
    ok = set(supported)
    reasons = dict(unsupported or {})
    out: List[Step] = []
    ignored: List[str] = []
    for step_item in steps:
        if step_item.name in ok:
            kw = dict(step_item.kwargs)
            kw["start"], kw["end"] = start, end
            out.append(replace(step_item, kwargs=kw))
        else:
            out.append(step_item)
            ignored.append(step_item.name)
    mkts = "、".join(sorted({step_item.market for step_item in steps})) or "—"
    print(f"{tag} 窗口 {start}~{end}（{mkts}）：注入 {len(out) - len(ignored)} 步，"
          f"忽略 {len(ignored)} 步", flush=True)
    for name in ignored:
        print(f"{tag}   · {name} 不按窗口：{reasons.get(name, '未登记原因')}", flush=True)
    return out


def _accepts_window(step: "Step") -> bool:
    """该步骤能否吃 `start`/`end`（2026-11-13 起查注册表，不按市场写死）。

    · `step.key` 非空（注册表内的取数步骤）→ 看该条目登记的 `params ∪ extra` 是否含
      `start` 且 `end`（登记在 `data.sources.dataset_registry`，单一真身）；
    · `step.key` 为空（本地派生）→ 只认 `_LOCAL_WINDOW_STEPS` 白名单。
    """
    if not step.key:
        return step.name in _LOCAL_WINDOW_STEPS
    try:
        e = sources_registry.entry(step.key)
    except Exception:                                   # noqa: BLE001 未登记按不支持处理
        return False
    keys = set(e.params) | set(e.extra)
    return "start" in keys and "end" in keys


def _apply_window(market: str, steps: Sequence["Step"],
                  window: Any) -> List["Step"]:
    """把窗口注入**支持区间**的步骤；不支持的**逐个打印**（不静默）。

    支持与否由 `_accepts_window` 判定（注册表登记参数），`market` 只用于日志前缀。
    """
    pair = _window_pair(window)
    if pair is None:
        return list(steps)
    start, end = pair
    out: List[Step] = []
    ignored: List[str] = []
    for step_item in steps:
        if _accepts_window(step_item):
            kw = dict(step_item.kwargs)
            kw["start"], kw["end"] = start, end
            out.append(replace(step_item, kwargs=kw))
        else:
            out.append(step_item)
            ignored.append(step_item.name)
    print(f"[refresh] 窗口 {start}~{end}（{market}）：注入 {len(out) - len(ignored)} 步，"
          f"忽略 {len(ignored)} 步", flush=True)
    for name in ignored:
        print(f"[refresh]   · {name} 不按窗口："
              f"{WINDOW_UNSUPPORTED.get(name, '该数据集未登记 start/end')}", flush=True)
    return out

F_HK_STOCK_LIST = sources_registry.spec("meta/hk_stock_list")
#: 美股「按票目录 → 分片」归并（2026-11-09）：抓数仍写按票，读侧已是分片。
F_US_SHARD_SYNC = sources_registry.spec("store.us_shard")
F_HK_KLINE = sources_registry.spec("kline/hk_daily")
F_US_STOCK_LIST = sources_registry.spec("meta/us_stock_list")
F_US_KLINE = sources_registry.spec("cross.us_kline_router")
F_US_KLINE_FUTU = sources_registry.spec("futu.us_kline")

#: 港美日线按代码裁剪时的单批上限：港股清单可达数千只，一次传全量会让日志与限流都难看清，
#: 拆批既能在日志里看到增量进度，也让「中途额度耗尽」留在可断点续跑的位置。
CODES_CHUNK = 400


@dataclass(frozen=True)
class Step:
    """一个抓数步骤（纯数据；`plan()` 的产物，`refresh()` 按序执行）。"""

    market: str                      # cn / hk / us
    name: str                        # 步骤名（日志与失败上报用）
    func: str                        # 实现：`包.模块:功能函数`（懒 import 后直接调）
    kwargs: Dict[str, Any] = field(default_factory=dict)   # 传给该实现的关键字参数
    why: str = ""                    # 这一步解决什么（日志可读，不参与执行）
    #: `data.sources.dataset_registry` 的 key（`tushare.kline` / `cross.us_kline_router` …）。
    #:
    #: **非空 = 走 `sources/guard.run_entry`**（自动加锁 / 收盘守卫 / 退市与冷却过滤 /
    #: 参数与注册表一致性校验）；**空 = 纯本地派生或跨层步骤**（基准池 / 收益宽表 / 状态位 /
    #: 宽表收口 / 数据体检 / 池步骤），仍走改造前的 `_impl()` 直接调用。
    #:
    #: 为什么必须用 registry key 而不是数据集 id：同一数据集可以有多个入口
    #: （`kline/us_daily` 的 primary 是 `cross.us_kline_router`，`futu.us_kline` 只抓复权因子），
    #: 按数据集 id 派发会走错入口。
    key: str = ""


#: 步骤**显示名**（2026-11-15 用户口径：日志里用「动词 + 名词」，`,` `meta`/`rf`/`mv`
#: 这类缩写单独出现没人看得懂）。**内部 key 不变**：`step.name` 仍用于 needs 裁剪、
#: 失败上报与 timings；这里只负责「怎么念给人和日志看」。
STEP_LABELS: Dict[str, str] = {
    "meta": "拉取元数据",
    "rf": "抓取无风险利率",
    "mv": "抓取估值",
    "pools": "构建基础板块池",
    "kline": "抓取日线行情",
    "bench_pools": "构建自建基准池",
    "ret": "计算日收益面板",
    "index": "抓取基准指数日线",
    "fundamental": "抓取财务四表",
    "capital_flow": "抓取资金行为",
    "futures": "抓取股指期货基差",
    "status": "回算行情状态位",
    "wide_store": "校验宽表分片",
    "verify": "体检数据完整性",
    # 港美链路
    "stock_list": "抓取清单快照",
    "kline_raw_hfq": "抓取日线原始与后复权",
    "kline_adj": "抓取复权因子",
    "us_shard_sync": "归并美股分片",
}


def label_of(name: str) -> str:
    """步骤显示名 = `动词 + 名词（key）`；未登记的步骤原样返回 key（不静默猜）。

    分批步骤（`kline#1/3`）与带参数的基准池（`bench_pools:smallFreeCapLiq`）都归到 base key，
    括号里保留完整 key，便于 grep 与失败上报对齐。
    """
    key = str(name or "")
    base = key.split("#")[0].split(":")[0]
    lab = STEP_LABELS.get(base)
    return f"{lab}（{key}）" if lab else key


# --------------------------------------------------------------------------- #
# 一、市场 / 板块 / 代码的归一（口径真身全在 contract/board.py）
# --------------------------------------------------------------------------- #
def markets_of_boards(boards: Iterable[str]) -> Tuple[str, ...]:
    """板块集合 → 涉及的市场（按 `MARKETS` 顺序去重，`cn/hk/us`）。"""
    seen = {board_mod.market_of_board(b) for b in boards}
    return tuple(market_name for market_name in board_mod.MARKETS if market_name in seen)


def _norm_markets(markets: Any, boards: Any,
                  codes: Any) -> Tuple[str, ...]:
    """确定要跑的市场：显式 markets > 板块反查 > 代码反查（都按 `MARKETS` 顺序）。"""
    if markets:
        given = {str(market_name).strip().lower() for market_name in markets}
        unknown = given - set(board_mod.MARKETS)
        if unknown:
            raise SystemExit(f"[refresh] 未知市场 {sorted(unknown)}（可选 {list(board_mod.MARKETS)}）")
        return tuple(market_name for market_name in board_mod.MARKETS if market_name in given)
    by_board = markets_of_boards(boards or ())
    if by_board:
        return by_board
    by_code = {board_mod.market_of_code(code) for code in (codes or ())}
    by_code.discard(None)
    out = tuple(market_name for market_name in board_mod.MARKETS if market_name in by_code)
    if not out:
        raise SystemExit(
            "[refresh] 没有可执行的市场：请显式给 markets / boards / codes 之一。\n"
            "  例：refresh.plan(boards=('cn_main', 'cn_gem'))\n"
            "      python scripts/fetch.py universe --market hk")
    return out


def _norm_boards(boards: Any) -> Tuple[str, ...]:
    """板块归一（全局名去重保序）；未知名直接报错。"""
    if not boards:
        return ()
    return tuple(board_mod.normalize_boards(list(boards)))


def _norm_codes(codes: Any) -> Tuple[str, ...]:
    """代码归一（去空白、大写、去重保序）。"""
    out: List[str] = []
    for code in codes or ():
        step_item = str(code).strip().upper()
        if step_item and step_item not in out:
            out.append(step_item)
    return tuple(out)


def _fmt_kwargs(kwargs: Dict[str, Any], limit: int = 160) -> str:
    """日志用参数串（代码批次可能很长，截断显示）。"""
    text = " ".join(f"{k}={param_value}" for k, param_value in kwargs.items())
    return text if len(text) <= limit else text[:limit] + f" …（共 {len(text)} 字符）"


# --------------------------------------------------------------------------- #
# 二、按市场展开步骤（本模块的「真身表」）
#
# **这里只有「下载 / 派生 / 校验」步骤**（2026-11-11 用户决议）：板块池与全市场名单
# 属股票集合阶段，步骤由 `equity_candidates.fetch.ingest` 生成并在外部拼进本表
# （顺序约束：universe / pools 必须在 kline 之前）。本模块**不 import 也不引用**
# 股票集合包，连步骤字符串都不出现——严格隔离。
# --------------------------------------------------------------------------- #
def _kline_steps(market: str, func: str, codes: Sequence[str],
                 extra: Optional[Dict[str, Any]] = None, name: str = "kline",
                 key: str = "") -> List[Step]:
    """港美日线步：有代码就按批裁剪（按需），没代码就交采集模块按清单全量。

    A 股 kline 不走这里：`tushare.kline.fetch_kline(codes=...)` 一次拿全量代码，
    内部按票循环（自带进度与限流），不需要按批拆步骤。

    `key` 是 registry key（同一数据集可能有多个入口：美股 raw+hfq 走 `cross.us_kline_router`、
    复权因子走 `futu.us_kline`），必须由调用方显式给。
    """
    extra = dict(extra or {})
    if not codes:
        return [Step(market, name, func, extra, "日线（按清单全量，未按代码裁剪）", key=key)]
    chunks = [codes[i:i + CODES_CHUNK] for i in range(0, len(codes), CODES_CHUNK)]
    out: List[Step] = []
    for i, chunk in enumerate(chunks, 1):
        step_name = name if len(chunks) == 1 else f"{name}#{i}/{len(chunks)}"
        out.append(Step(market, step_name, func,
                        dict(extra, codes=",".join(chunk)),
                        f"日线（按需 {len(chunk)} 只）", key=key))
    return out


def _market_steps(market: str, boards: Sequence[str], codes: Sequence[str],
                  live_codes: Optional[Sequence[str]] = None,
                  attrs: Optional[Mapping[str, Mapping[str, Any]]] = None,
                  benches: Optional[Sequence[str]] = None) -> List[Step]:
    """单个市场的步骤序列（顺序即执行顺序）。

    `codes` = 调用方算好的抓数名单（股票集合阶段在 `equity_candidates.fetch.plan`）。
    **数据层不认识股票集合包**：这里只把它当作「要抓哪些票」的入参；
    为空时采数函数按 `data/scope.py::self_upper_bound` 兜底并打印口径。
    `live_codes` = 线上策略并集（体检口径；缺省同 `codes`，由 `plan(live_codes=...)` 传入）。

    `attrs`（2026-11-13，**属性维度**）：`{数据集 id: {子集参数: 取值}}`，由
    `equity_candidates.fetch.plan.build_plan` 从策略因子 `inputs` 推导。本函数只把它翻成
    步骤 kwargs（`tasks` / `codes`），**不认识任何策略**；`None` = 未声明 → 该步骤按旧口径
    整包抓取（宁多抓），`()` = 明确不需要（由 `needs` 把整步裁掉）。
    `benches`（自建指数）：`None` = 未声明 → 旧行为 `smallFreeCapLiq`；`()` = 明确不建 → 不生成该步；
    非空 = 按声明逐个建（每次一个步骤，日志可分辨）。
    """
    _attrs = attrs or {}

    def _attr(dataset: str, param: str) -> Any:
        """取属性子集（None = 未声明；空元组 = 声明为空）。"""
        rec = _attrs.get(dataset)
        if not isinstance(rec, Mapping) or param not in rec:
            return None
        return tuple(rec.get(param) or ())

    if market == "hk":
        steps = [
            Step("hk", "stock_list", F_HK_STOCK_LIST, {},
                 "港股清单快照（板块真身，覆盖写；需 FutuOpenD）", key="futu.hk_stock_list"),
        ]
        steps += _kline_steps("hk", F_HK_KLINE, codes, key="futu.hk_kline")
        # 2026-11-18：港股**指数**日线 + 估值（`method: index` 九档的载体；与个股链路互不依赖）
        steps += [
            Step("hk", "hk_index_daily", F_HK_INDEX, {},
                 "港股指数日线（HSI / HSTECH，东财；存在即跳过，剔当日未收盘 bar）",
                 key="akshare.hk_index"),
            Step("hk", "hk_index_pe_ttm", F_HK_INDEX_PE, {},
                 "港股指数 PE-TTM 周频（蛋卷 HKHSI / HKHSTECH；保留观测日）",
                 key="akshare.danjuan_pe"),
            Step("hk", "hk_index_pe_monthly", F_HK_INDEX_PE_M, {},
                 "恒指月度静态 PE + 股息率（乐咕 1973-05 起；与 TTM 不可混说）",
                 key="akshare.legulegu_pe"),
        ]
        return steps

    if market == "us":
        steps = [
            Step("us", "stock_list", F_US_STOCK_LIST, {},
                 "美股清单快照（板块真身，覆盖写；需 FutuOpenD）", key="futu.us_stock_list"),
        ]
        steps += _kline_steps("us", F_US_KLINE, codes,
                              extra={"what": "raw,hfq"}, name="kline_raw_hfq",
                              key="cross.us_kline_router")
        steps += _kline_steps("us", F_US_KLINE_FUTU, codes,
                              extra={"adjust": "adj"}, name="kline_adj",
                              key="futu.us_kline")
        # 2026-11-09：美股抓数只写按票目录，读侧已改分片 → 必须有一步把增量归并进分片，
        # 否则 `us_daily` 分片的 last_day 永远停在换底那天，美股信号停滞。
        steps += [Step("us", "us_shard_sync", F_US_SHARD_SYNC, {"lookback": 10},
                       "美股按票目录 → us_daily 分片（增量归并，幂等）", key="store.us_shard")]
        return steps

    raise SystemExit(f"[refresh] 未实现的市场 {market!r}（可选 {list(board_mod.MARKETS)}）")


# --------------------------------------------------------------------------- #
# 三、计划（纯函数，不执行、不联网）
# --------------------------------------------------------------------------- #
def plan(markets: Any = None, boards: Any = None, codes: Any = None, *,
         include_weekly: bool = False, weekly_only: bool = False,
         needs: Optional[Iterable[str]] = None,
         window: Optional[Any] = None,
         live_codes: Optional[Iterable[str]] = None,
         attrs: Optional[Mapping[str, Mapping[str, Any]]] = None,
         benches: Optional[Sequence[str]] = None) -> List[Step]:
    """按需求给出有序步骤表（纯函数：不读盘、不联网、不写盘）。

    · `boards`：全局板块名（`cn_main` / `us_all` / `hk_main` …）——决定跑哪些市场的哪些板块池
      （池步骤本身由 `equity_candidates.fetch.ingest` 注入，本函数不生成）；
    · `codes`：ts_code 集合（`600519.SH` / `00700.HK` / `AAPL`）——按票采集的抓数名单
      （cn 的 kline / fundamental / capital_flow、港美日线）；由调用方
      （`equity_candidates.fetch.ingest`）算好传入，**数据层不认识股票集合包**；
    · `live_codes`：**线上策略并集**（体检口径，`verify` 的 `live_codes=`）；缺省同 `codes`。
      与 `codes` 分开是因为抓数名单是「含全市场名单的上界」，用它体检会把覆盖率变成
      「自己比自己」。调用方不传时保持旧行为（= `codes`）；
    · `markets`：显式指定市场；**只给 markets 不给 boards** 时按该市场全部板块展开
      （手工补数场景，如 `market="hk"`）；三者都为空直接报错（不允许「悄悄抓全部」）。
    · `include_weekly`：是否带 `WEEKLY_ONLY_STEPS`（财务/资金/基差）。**缺省 False = 每日口径**，
      线上 18:35 那条链路就是它；手工补数入口 `scripts/fetch.py refresh` 传 True。
    · `weekly_only`：只跑周频步骤（周频 timer 用）。
    · `needs`：**按线上策略引用裁剪**（2026-11-10）。`None` = 不裁剪、行为与改造前完全一致
      （手工补数入口走这条）；给集合则只保留「集合 ∪ `UNCUT_STEPS`」，被裁的在这里**显式打印**
      （不允许静默消失）。集合的推导见 `data/requirements.py::required_steps`。
      豁免步骤（`index`，2026-11-25）是「策略不读也必须每天推进」的公共数据，理由见
      `UNCUT_STEPS` 的注释。
    · `window`：**严格区间**（2026-11-11，`(start, end)` 或 `ConfigSpec`）。给定时只把
      `start`/`end` 注入**该数据集已登记 start/end** 的步骤（2026-11-13 起查
      `dataset_registry`，不再按市场写死表）；其余步骤**逐个打印不按窗口的原因**。
      `None` = 完全旧行为（`predict.py` 每日链路走这条）。
    · `attrs`：**属性维度**（2026-11-13）`{数据集 id: {子集参数: 取值}}`，决定
      `fundamental` 补哪几张表、`capital_flow` 跑哪几个子任务、`index` 抓哪些指数代码。
      `None` = 未声明（各步骤按旧口径整包抓取）。
    · `benches`：**自建指数**声明（`None` = 未声明按历史缺省 `smallFreeCapLiq`；`()` = 明确不建；
      非空 = 按声明逐个建，一个指数一个步骤）。
    """
    mkts = _norm_markets(markets, boards, codes)
    bl = _norm_boards(boards)
    if not bl:                                   # 只给了市场 → 该市场全部板块
        bl = tuple(b for market_name in mkts for b in board_mod.boards_of_market(market_name))
    cl = _norm_codes(codes)
    lv = _norm_codes(live_codes if live_codes is not None else codes)

    steps: List[Step] = []
    for market_name in mkts:
        board_group = tuple(b for b in bl if board_mod.market_of_board(b) == market_name)
        code_group = tuple(code for code in cl if board_mod.market_of_code(code) == market_name)
        live_group = tuple(code for code in lv if board_mod.market_of_code(code) == market_name)
        msteps = _market_steps(market_name, board_group, code_group, live_group,
                               attrs=attrs, benches=benches)
        if weekly_only:
            msteps = [step_item for step_item in msteps if step_item.name in WEEKLY_ONLY_STEPS]
        elif not include_weekly:
            msteps = [step_item for step_item in msteps if step_item.name not in WEEKLY_ONLY_STEPS]
        if needs is not None:
            # `UNCUT_STEPS`（2026-11-25）：策略没读到也必须跑的步骤（现只 `index`）。
            # 否则「线上策略不读指数」就会把基准指数日线整步裁掉 → 指数末端静默冻结。
            # **`needs` 侧也要过 `_needs_key`**（2026-11-25）：策略按落盘口径声明
            # `kline_raw_hfq` / `kline_adj`（美股财报线 `FETCH_STEPS`），而步骤名归一后都是
            # `kline`；只归一右侧会让两侧永不相交 → 美股行情两步每天被裁、行情静默冻结
            # （实测 2026-11-13 起 `us raw_close` 停在 20261113，推理报「行情落后 8 个工作日」）。
            want = {_needs_key(need) for need in needs} | UNCUT_STEPS
            # 步骤名可能带后缀：`bench_pools:<指数名>`（按声明多指数）与 `kline#1/3`
            # （按票分批）。裁剪按**基础名**判，否则一条策略声明 `bench_pools` 会把
            # 它自己展开出来的步骤全裁掉（2026-11-13）。
            dropped = [step_item.name for step_item in msteps if _needs_key(step_item.name) not in want]
            msteps = [step_item for step_item in msteps if _needs_key(step_item.name) in want]
            if dropped:
                # 「再裁掉」：周频三步若已按每日口径排除，这里只是在其之上继续收窄
                print(f"[refresh] 按策略引用裁剪：{market_name} 再裁掉 {len(dropped)} 步"
                      f"（{'、'.join(label_of(dropped_step) for dropped_step in dropped)}）", flush=True)
        if window is not None:
            msteps = _apply_window(market_name, msteps, window)
        steps += msteps

    # 代码与市场不一致时明确告警（不静默丢代码）：boards 决定的市场之外，代码不会被用来抓数。
    orphan = tuple(code for code in cl if board_mod.market_of_code(code) not in mkts)
    if orphan:
        print(f"[refresh] ⚠️ 以下代码所属市场不在本次范围（boards 只声明了 {list(mkts)}）："
              f"{list(orphan)[:5]}{' …' if len(orphan) > 5 else ''}", flush=True)
    return steps


def describe(steps: Sequence[Step]) -> List[Dict]:
    """把步骤表渲染成可打印/可入库的摘要（预览脚本与日志共用）。"""
    return [{"market": step_item.market, "name": step_item.name, "func": step_item.func, "key": step_item.key,
             "kwargs": dict(step_item.kwargs), "why": step_item.why} for step_item in steps]


def print_plan(steps: Sequence[Step]) -> None:
    """打印计划（预览脚本共用；不执行任何步骤）。"""
    if not steps:
        print("[refresh] 计划为空（没有需要抓的市场/板块）", flush=True)
        return
    print(f"[refresh] 抓数计划 {len(steps)} 步（只打印，不执行）：", flush=True)
    cur = None
    for step_item in steps:
        if step_item.market != cur:
            cur = step_item.market
            print(f"  ── {step_item.market}（{board_mod.MARKET_LABELS.get(step_item.market, step_item.market)}）──", flush=True)
        print(f"   · {label_of(step_item.name)}  {step_item.func} {_fmt_kwargs(step_item.kwargs)}", flush=True)
        if step_item.why:
            print(f"     └ {step_item.why}", flush=True)


# --------------------------------------------------------------------------- #
# 四、执行（进程内 import 调用）
# --------------------------------------------------------------------------- #
def _impl(func: str) -> Any:
    """`"包.模块:函数"` → 可调用对象（执行时才 import）。"""
    mod_name, _, attr = str(func).partition(":")
    if not attr:
        raise SystemExit(f"[refresh] 步骤声明非法：{func!r}（应为 '包.模块:函数'）")
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise SystemExit(
            f"[refresh] 步骤实现不存在：{mod_name}（{e}）\n"
            f"  可能原因：数据层/策略目录被重构后路径未同步。\n"
            f"  修复：确认 `{func}` 的新位置，并同步 src/data/refresh.py 的 F_* 常量与步骤表。") from e
    fn = getattr(mod, attr, None)
    if fn is None:
        raise SystemExit(f"[refresh] 模块 {mod_name} 里没有 {attr!r}（检查步骤表）")
    return fn


def _run_step(step: Step, *, force_lazy: bool = False) -> int:
    """跑一步，返回退出码（0 成功 / 2 取数锁 / 其它失败）。

    **三种派发**（2026-11-12 接口抽象后）：

    | 条件 | 走哪 | 额外获得 |
    |---|---|---|
    | `step.key` 非空 且 步骤属懒抓 | `sources/modes.lazy` | 四道闸判定 + **成功后写水位**（本函数不再写） |
    | `step.key` 非空 | `sources/guard.run_entry` | 锁 / 收盘守卫 / 退市与冷却过滤 / 参数与注册表一致性校验 |
    | `step.key` 为空 | 改造前的 `_impl()` | 纯本地派生或跨层步骤（基准池 / 收益宽表 / 状态位 / 宽表收口 / 体检 / 池步骤） |

    **不捕获普通异常**：异常向上冒泡到 `refresh()` 统一转成 `failures`，避免半吞半报。
    """
    from data.store._data_lock import DataLockBusy

    print(f"[refresh] ===== {step.market}·{label_of(step.name)} ===== "
          f"{step.key or step.func} {_fmt_kwargs(step.kwargs)}", flush=True)
    try:
        if step.key and step.name in WEEKLY_ONLY_STEPS:
            from data.sources import modes

            run_result = modes.lazy(step.key, step.kwargs, force=force_lazy)
        elif step.key:
            from data.sources import guard

            run_result = guard.run_entry(step.key, step.kwargs)
        else:
            run_result = _impl(step.func)(**step.kwargs)
    except DataLockBusy:
        raise
    except SystemExit as e:          # 库函数里的快速失败（口径不符 / 校验不过）
        code = e.code if isinstance(e.code, int) else 1
        print(f"[refresh] {step.market}·{label_of(step.name)} 中止：{e}", flush=True)
        return code or 1
    # 返回值取值：
    #   · `sources` 系的取数入口统一返回 `FetchResult`（`data.sources.fetch_contract`）→ 取它的 exit_code，
    #     并把「行数 / 跳过数 / 单标的失败数」打进日志；
    #   · 其它步骤（宽表收口 / 体检 / 池 / 收益宽表）返回 None 或 int：
    #     `None` 视为成功；`int` 当退出码；其它对象视为成功（`int(tuple)` 会抛 TypeError）。
    if isinstance(run_result, FetchResult):
        rc = run_result.exit_code
        print(f"[refresh] {step.market}·{label_of(step.name)} {run_result.describe()}", flush=True)
    else:
        rc = 0 if run_result is None else (run_result if isinstance(run_result, int) else 0)
    if rc == 0:
        print(f"[refresh] {step.market}·{label_of(step.name)} 完成", flush=True)
    return rc


def _parallel_lazy() -> bool:
    """懒步是否与主链**并行**（真身 `config/data/fetch.yaml::parallel.lazy_with_main`）。

    为什么可以并行：懒步（财务四表 / 资金流 / 期货基差）只写各自目录，主链（行情宽表 +
    池 + 状态位）只写 `data/kline` 与 `data/meta`，**写集不相交**；取数锁也已改成
    进程级可重入（`data/store/_data_lock.py`），同进程多线程共享一把锁不再互相解锁。
    """
    try:
        from common.util import params as params_mod

        fetch_config = params_mod.load("data/fetch.yaml") or {}
        return bool(int((fetch_config.get("parallel") or {}).get("lazy_with_main", 1)))
    except Exception:                                   # noqa: BLE001
        return True


def _run_lazy_step(step: Step, *, force_lazy: bool = False) -> Dict[str, Any]:
    """并行路径里执行一个懒步：**不抛异常**（结果由主线程汇总）。

    水位由 `sources/modes.lazy` 在成功后自己写（2026-11-12 起），本函数不再代写；
    `lazy.pick()` 每次最多放行一个懒步，因此并行路径同时只有一个线程写水位 JSON，
    不存在「读-改-写」丢更新。

    返回 `{"status", "seconds", "error"}`；`status ∈ ok / lock_busy / warn`。
    与串行路径的语义一致：懒步失败只记 `warnings`，不进 `failures`。
    """
    from data.store._data_lock import DataLockBusy

    t0 = time.time()
    try:
        rc = _run_step(step, force_lazy=force_lazy)
    except DataLockBusy as e:
        return {"status": "lock_busy", "seconds": round(time.time() - t0, 3), "error": str(e)}
    # `SystemExit` 显式列出：`_impl()`（步骤实现缺失 / 步骤声明非法）抛的是它，
    # 而它继承 `BaseException`，`except Exception` 捕不到 —— 在线程里漏出去会变成
    # 「懒步没实现却杀掉整轮 refresh」。同时**不**捕 `KeyboardInterrupt`
    # （用户按 Ctrl-C 就该立刻停，不该被当成「懒步失败」吞掉）。
    except (Exception, SystemExit) as e:                # noqa: BLE001
        return {"status": "warn", "seconds": round(time.time() - t0, 3),
                "error": f"{type(e).__name__}: {e}"}
    sec = round(time.time() - t0, 3)
    if rc == 0:
        return {"status": "ok", "seconds": sec}
    if rc == 2:
        return {"status": "lock_busy", "seconds": sec}
    return {"status": "warn", "seconds": sec, "error": f"退出码 {rc}"}


def refresh(markets: Any = None, boards: Any = None, codes: Any = None, *,
            include_weekly: bool = False, weekly_only: bool = False,
            lazy_weekly: bool = True,
            needs: Optional[Iterable[str]] = None,
            window: Optional[Any] = None,
            live_codes: Optional[Iterable[str]] = None,
            attrs: Optional[Mapping[str, Mapping[str, Any]]] = None,
            benches: Optional[Sequence[str]] = None,
            on_step: Optional[Any] = None) -> Dict:
    """执行计划：逐步进程内调用，按市场隔离失败。

    返回 `{"ok", "steps", "done", "skipped_markets", "failures"}`：
      · `skipped_markets`：因取数锁被占用（`DataLockBusy`，等价退出码 2）整体跳过的市场
        （复用已落盘数据）；
      · `failures`：`[{market, step, func, exit_code, error}]`——首个硬失败即停，其余步骤不再执行。
    `include_weekly` / `weekly_only` 语义同 `plan()`：`plan()` 视角下**缺省不带周频步骤**。

    `lazy_weekly=True`（2026-11-09 起缺省）：周频三步（财务/资金流/基差）**回到每日计划**，
    但执行前逐个问 `data.freshness.lazy.due()`——有水数据才真跑，否则毫秒级跳过；且**每天最多跑一步**
    （三步全跑要 6~7 分钟，摊到每天 2~3 分钟更好排障）。懒步失败只记 `warnings`（不写水位、
    次日自动重试），**不进 `failures`**——财务数据缺失不该阻断当日信号。

    `needs`（2026-11-10）：**按线上策略引用裁剪**，语义同 `plan(needs=...)`。三个约定：
      · `None` = 不裁剪（手工补数入口保持旧行为）；
      · 若 `needs` 里含周频步骤（策略真的用财务/资金流因子），**自动视为 include_weekly**，
        但这些步骤仍要过 `lazy.due()` 的到期判定（不因为「被引用」就每天全跑）；
      · 裁剪只影响「跑哪些步骤」，不影响任何步骤内部口径。

    返回额外含 `lazy_skipped`（`[{step, why}]`）、`warnings`（懒步失败/推迟说明）、
    `dropped`（被裁步骤名）与 `timings`（`[{market, step, seconds, status}]`）。
    """
    need_set = set(needs) if needs is not None else None
    need_weekly = bool(need_set and (need_set & set(WEEKLY_ONLY_STEPS)))
    inc = (include_weekly or lazy_weekly or need_weekly) and not weekly_only
    steps = plan(markets=markets, boards=boards, codes=codes,
                 include_weekly=inc, weekly_only=weekly_only, needs=needs, window=window,
                 live_codes=live_codes, attrs=attrs, benches=benches)
    dropped: List[str] = []
    if needs is not None:
        full_steps = plan(markets=markets, boards=boards, codes=codes,
                          include_weekly=inc, weekly_only=weekly_only, window=window,
                          live_codes=live_codes, attrs=attrs, benches=benches)
        dropped = [step_item.name for step_item in full_steps if step_item not in steps]
    return run_steps(steps, lazy_weekly=lazy_weekly, weekly_only=weekly_only,
                     dropped=dropped, on_step=on_step)


def run_steps(steps: Sequence[Step], *, lazy_weekly: bool = True, weekly_only: bool = False,
        dropped: Optional[Sequence[str]] = None,
        on_step: Optional[Any] = None) -> Dict:
    """执行一张**已经拼好的**步骤表（可与外部注入的步骤拼接，见 `equity_candidates.fetch.ingest`）。

    与 `refresh()` 的唯一区别：不做 `plan()`，直接把传入步骤按序执行。
    `steps` 为空返回零值结果；其余语义（收盘守卫 / 懒步 / 取数锁 / 失败隔离 / timings）
    与 `refresh()` 逐位一致。`dropped` 由调用方传入（`plan(needs=...)` 裁掉的步骤名），
    本函数不重算计划——它只认「你给我的这张表」。

    `on_step(cur, total, step)`（2026-11-15）：每步**执行前**回调一次，供推理链路打印
    `[抓数 i/n] <这一步在做什么>`；`None` = 不回调（数据层默认零输出，打印属表现层）。
    """
    from data.store._data_lock import DataLockBusy

    if not steps:
        return {"ok": True, "steps": 0, "done": 0, "skipped_markets": [], "failures": [],
                "dropped": [], "timings": []}

    # 收盘守卫：盘中一律不抓数（硬失败，不静默跳过）。口径见 config/data/session.yaml。
    from data.freshness import session as session_guard

    session_guard.guard(
        sorted({step_item.market for step_item in steps}),
        reason=f"抓数编排 {len(steps)} 步（{'、'.join(step_item.name for step_item in steps[:8])}…）")

    # 编排层持锁（2026-11-12）：`guard.run_entry` 每步都会 acquire/release 一层，
    # 若外层不持锁，步骤之间会**真的解锁** → 别的进程可以插进来写同一批文件。
    # 这里 acquire 一次且不 release（进程退出由 `_data_lock` 的 atexit 兜底），
    # 与改造前「入口各自 acquire 后一直持有到进程结束」等价。
    from data.store import _data_lock

    if _data_lock.depth() == 0:
        _data_lock.acquire(f"refresh:{len(steps)}步")

    # 懒抓取：先算出「今天最多放行哪一个」周频步，其余打印跳过原因（不再进 _run_step）
    lazy_skip: Dict[str, str] = {}
    lazy_run = set()
    if lazy_weekly and not weekly_only:
        from data.freshness import lazy as _lazy
        from data.freshness import session as _session
        from data.store import wide_meta as _wm

        cand = [step_item.name for step_item in steps if step_item.name in WEEKLY_ONLY_STEPS]
        if cand:
            expected = _session.latest_closed_day("cn") or ""
            frontier = str(_wm.read_field_index("cn", "raw_vol").get("last_day") or "")
            run_now, skip_now = _lazy.pick(cand, expected=expected, frontier=frontier)
            lazy_run = set(run_now)
            lazy_skip = dict(skip_now)
            for step_name, why in skip_now:
                print(f"[refresh] cn·{label_of(step_name)} 跳过（{why}）", flush=True)

    skipped: List[str] = []
    failures: List[Dict] = []
    lazy_skipped: List[Dict] = []
    warnings: List[str] = []
    timings: List[Dict] = []
    done = 0

    def _timed(step: Step, t0: float, status: str) -> None:
        """记一条分步耗时（`predict.py` 用它打印最慢几步；失败/跳过也记，便于排障）。"""
        timings.append({"market": step.market, "step": step.name,
                        "seconds": round(time.time() - t0, 3), "status": status})

    # 并行（2026-11-10）：把「今天真要跑」的懒步放后台，与主链同时进行。
    # 依据：懒步只写各自目录（财务/资金流/期货），主链只写行情宽表与池，写集不相交；
    # 不并行时补数轮会是「主链 2 分钟 + 懒步 N 分钟」的简单相加。
    lazy_exec = None
    lazy_futs: Dict[Any, Step] = {}
    parallel_names = set()
    if lazy_run and _parallel_lazy():
        from concurrent.futures import ThreadPoolExecutor

        todo_lazy = [step_item for step_item in steps if step_item.name in WEEKLY_ONLY_STEPS and step_item.name in lazy_run]
        if len(todo_lazy) >= 1 and len(todo_lazy) < len(steps):
            lazy_exec = ThreadPoolExecutor(max_workers=len(todo_lazy),
                                           thread_name_prefix="lazy")
            for step_item in todo_lazy:
                lazy_futs[lazy_exec.submit(_run_lazy_step, step_item, force_lazy=weekly_only)] = step_item
                parallel_names.add(step_item.name)
            print("[refresh] 懒步并行：%s（与主链同时跑；日志会交错）"
                  % "、".join(label_of(step_item.name) for step_item in todo_lazy), flush=True)

    # try/finally（2026-11-10）：主链任何异常退出都要关线程池 —— 否则懒步线程可能在
    # `refresh()` 返回后继续写盘（表现为「进程退出了数据还在变」），排障时极难定位。
    # 正常路径在 join 段 `shutdown(wait=True)` 等线程跑完；异常路径 finally 里
    # `shutdown(wait=False)` 只做「不再接受新任务 + 标记」，不阻塞主线程收尾。
    try:
        for step_index, step in enumerate(steps):
            t_step = time.time()
            if step.market in skipped:
                _timed(step, t_step, "skipped_market")
                continue
            if step.name in parallel_names:
                continue                    # 已在后台线程执行，结果在循环后统一汇总
            if step.name in WEEKLY_ONLY_STEPS and lazy_weekly and not weekly_only:
                if step.name not in lazy_run:
                    lazy_skipped.append({"step": step.name,
                                         "why": lazy_skip.get(step.name, "未到期")})
                    _timed(step, t_step, "lazy_skip")
                    continue
            try:
                if on_step is not None:
                    on_step(step_index + 1, len(steps), step)
                rc = _run_step(step, force_lazy=weekly_only)
            except DataLockBusy as e:
                skipped.append(step.market)
                print(f"[refresh] ⚠️ {step.market}·{label_of(step.name)} 因取数锁被占用（{e.exit_code}），"
                      f"跳过 {step.market} 剩余步骤，复用已落盘数据继续", flush=True)
                _timed(step, t_step, "lock_busy")
                continue
            except Exception as e:  # noqa: BLE001  单步异常 = 硬失败（带原始异常文本上报）
                if lazy_weekly and step.name in WEEKLY_ONLY_STEPS:
                    warnings.append(f"{step.name} 异常（{type(e).__name__}: {e}），"
                                    f"水位不更新，次日重试")
                    print(f"[refresh] ⚠️ {step.market}·{label_of(step.name)} 异常（懒步，不中断）："
                          f"{type(e).__name__}: {e}", flush=True)
                    _timed(step, t_step, "warn")
                    continue
                failures.append({"market": step.market, "step": step.name, "func": step.func,
                                 "exit_code": "error", "error": f"{type(e).__name__}: {e}"})
                print(f"[refresh] ✗ {step.market}·{label_of(step.name)} 异常："
                      f"{type(e).__name__}: {e}", flush=True)
                _timed(step, t_step, "failed")
                break
            if rc == 0:
                done += 1
                # 懒步水位由 `sources/modes.lazy` 在成功后自己写（2026-11-12）；
                # 这里不再代写，避免「两处都写」把 `last_fetch_day` 提前推进。
                _timed(step, t_step, "ok")
                continue
            if rc == 2:
                skipped.append(step.market)
                print(f"[refresh] ⚠️ {step.market}·{step.name} 因取数锁被占用（退出码 2），"
                      f"跳过 {step.market} 剩余步骤，复用已落盘数据继续", flush=True)
                _timed(step, t_step, "lock_busy")
                continue
            if lazy_weekly and step.name in WEEKLY_ONLY_STEPS:
                warnings.append(f"{step.name} 失败（退出码 {rc}），水位不更新，次日重试")
                print(f"[refresh] ⚠️ {step.market}·{step.name} 失败（懒步，不中断，退出码 {rc}）",
                      flush=True)
                _timed(step, t_step, "warn")
                continue
            failures.append({"market": step.market, "step": step.name,
                             "func": step.func, "exit_code": rc})
            print(f"[refresh] ✗ {step.market}·{step.name} 失败（退出码 {rc}），停止后续步骤",
                  flush=True)
            _timed(step, t_step, "failed")
            break
        # 汇总后台懒步结果（语义与串行完全一致：ok 计数 + 写水位；失败只记 warnings）
        if lazy_exec is not None:
            for fut, step_item in lazy_futs.items():
                try:
                    step_result = fut.result()
                # `SystemExit` 不是 `Exception` 子类：`_impl()` 解析步骤函数名失败时抛的正是它。
                # 不捕它会让「懒步没实现」从 join 处穿透，**直接杀掉整轮 refresh**——
                # 那与「懒步失败只记 warnings、次日重试」的串行语义相悖（2026-11-10 修）。
                except (Exception, SystemExit) as e:    # noqa: BLE001
                    step_result = {"status": "warn", "seconds": 0.0,
                         "error": f"{type(e).__name__}: {e}"}
                timings.append({"market": step_item.market, "step": step_item.name,
                                "seconds": step_result.get("seconds", 0.0), "status": step_result["status"]})
                if step_result["status"] == "ok":
                    done += 1                           # 水位已由 modes.lazy 写
                elif step_result["status"] == "lock_busy":
                    if step_item.market not in skipped:
                        skipped.append(step_item.market)
                    print(f"[refresh] ⚠️ {step_item.market}·{step_item.name} 因取数锁被占用（并行路径），"
                          f"复用已落盘数据继续", flush=True)
                else:
                    warnings.append(f"{step_item.name} 失败（{step_result.get('error') or step_result['status']}），"
                                    f"水位不更新，次日重试")
                    print(f"[refresh] ⚠️ {step_item.market}·{step_item.name} 失败（懒步，不中断）："
                          f"{step_result.get('error') or step_result['status']}", flush=True)
            lazy_exec.shutdown(wait=True)
    finally:
        if lazy_exec is not None:
            lazy_exec.shutdown(wait=False)

    return {"ok": not failures, "steps": len(steps), "done": done,
            "skipped_markets": skipped, "failures": failures,
            "lazy_skipped": lazy_skipped, "warnings": warnings,
            "dropped": list(dropped or ()), "timings": timings}
