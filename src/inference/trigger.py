# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md @ DOC-ANCHOR:inference/trigger.py

trigger：**线上策略定时触发的唯一真身读取器**（`predict/trigger.yaml` → 计划 / 渲染 / 校验）。

## 为什么有它（2026-11-12）

触发事实改造前散在三处，改一条策略的触发点要同时动两个文件：

| 事实 | 改造前在哪 | 漏改的表现 |
|---|---|---|
| 什么时候跑 | `deploy/systemd/*.timer` 的 `OnCalendar` | 按旧时点跑，当天数据没到就标 stale |
| 跑哪条策略 | `quant-inference-us.service` 的 `ExecStart` 参数 | 跑错策略 / 报「未知策略」 |
| 谁是默认策略 | 根 `predict.py` 的「无参 = predict/ 下唯一策略」 | 新增策略后无参调用歧义 |

现在 `predict/trigger.yaml` 是唯一真身，`deploy/systemd/` 是渲染产物，本模块负责：
**解析 → 打印（`describe`）→ 渲染（`render`）→ 与磁盘上的 unit 逐字段比对（`check_units`）**。

## 字段表（`predict/trigger.yaml` 的 `triggers[*]`）

| 字段 | 必填 | 含义 |
|---|---|---|
| `strategy` | ✅ | 对应 `predict/<strategy>/predict.yaml` 的策略目录名（缺目录会红） |
| `timer` / `service` | ✅ | unit 名（不含后缀），也与 `deploy/systemd/` 的文件名一致 |
| `on_calendar` | ✅ | systemd `OnCalendar` 表达式（含时点与星期约束） |
| `market` | | `cn` / `hk` / `us`，只作人读与交叉校验（真实市场来自交付物） |
| `persistent` | | 错过时点是否补跑（缺省 `true`） |
| `accuracy_sec` | | 触发精度（缺省 `1min`） |
| `randomized_delay_sec` | | 随机延迟秒（缺省 `0`；多个 timer 同时刻时用来错峰） |
| `exec_args` | | `python predict.py` 之后的参数列表；**空 = 不传参 = 跑写死的默认策略**（`discover.DEFAULT_STRATEGY`，校验会比对两者） |
| `timeout_start_sec` | | service 的 `TimeoutStartSec`（0 = 不比对） |
| `nice` | | service 的 `Nice`（0 = 不比对） |
| `log` | | 追加日志路径（相对仓库根），比对 `StandardOutput` / `StandardError` 的后缀 |
| `description` / `doc` | | 仅用于渲染预览与人读，不参与一致性判定 |

## 为什么不做 `--write`（自动覆盖 unit）

`deploy/systemd/` 的 unit 里有大量**历史事故注释**（例如美股 05:00→07:00 的改动原因、
TimeoutStartSec 从 3600→7200 的推导），自动渲染会把这些抹掉。它们的价值在于「下次改时
知道为什么是现在这个数」。所以本模块只**校验**关键字段 + **打印**渲染文本，覆盖由人工执行，
且必须看 diff。校验覆盖的字段恰好是「错了就静默跑错」的那些：时点、Unit、ExecStart 参数、
超时、日志路径。

## 边界

- 只读：不写任何文件（`load` / `describe` / `render` / `check_units` 都是纯函数 + 只读 IO）。
- 不认识策略内容：只知道「策略目录名」，不读 `predict.yaml` 的字段（那是 `inference.discover` 的事）。
- 不启停服务：`systemctl --user` 是运维动作，脚本只打印命令提示。

## 起跑时点的下界从哪来（2026-11-13 加）

`config/inference/data_ready.yaml::markets.<市场>.data_ready_at` = 该市场「当天最新行情最早
几点（北京时间）能拿到」。`check_units` 校验 `OnCalendar` 的时点**不得早于**它：早于它
等于「数据还没发布就去跑」，当天必然判 failed（这类错误在没有校验时只会表现为「某天莫名
失败」，很难归因）。`OnCalendar` 里的时刻一律按**本机时区（= 北京）**解释，与
`deploy/systemd/` 的既有写法一致。
"""
from __future__ import annotations

import configparser
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .registry import DATA_READY_FILE

__all__ = [
    "DEPLOY_DIR",
    "PATH",
    "Trigger",
    "check_units",
    "describe",
    "load",
    "render",
]

#: 声明文件（相对工作区根）
PATH = "predict/trigger.yaml"
#: unit 产物目录（相对工作区根）
DEPLOY_DIR = "deploy/systemd"
#: 唯一推理入口（service 的 `ExecStart` 必须是它）
ENTRY = "predict.py"
#: 仓库内 unit 的命令行前缀（`%h` 由 systemd 展开为用户家目录）
CMD_PREFIX = "%h/retail-ashare-quant/.venv/bin/python"

_MARK = ("⚠️ 本文件由 predict/trigger.yaml 渲染（`python scripts/fetch.py trigger-render` 可打印对照），"
         "不要裸改；改 YAML 后必须同步本文件，否则 smoke 第 22 项报红。")
_EXEC_RE = re.compile(r"predict\.py\s*(.*)$")
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
#: `HH:MM` / `HH:MM:SS`（整串，就绪时间用）
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
#: 从 `OnCalendar` 里抓时刻（前面不能是数字，避免 `2026-11-13` 之类的假匹配）
_CLOCK_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")


def _ws() -> str:
    """工作区根（`src/inference/trigger.py` 上溯三层）。"""
    file_path = os.path.abspath(__file__)
    for _ in range(3):
        file_path = os.path.dirname(file_path)
    return file_path


# --------------------------------------------------------------------------- #
# 一、解析
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Trigger:
    """一条线上策略的定时触发（字段含义见模块 docstring 的字段表）。"""

    strategy: str
    timer: str
    service: str
    on_calendar: str
    market: str = "cn"
    persistent: bool = True
    accuracy_sec: str = "1min"
    randomized_delay_sec: int = 0
    exec_args: Tuple[str, ...] = ()
    timeout_start_sec: int = 0
    nice: int = 0
    log: str = ""
    description: str = ""
    doc: str = ""

    @property
    def unit_file(self) -> str:
        return self.service + ".service"

    @property
    def timer_file(self) -> str:
        return self.timer + ".timer"

    @property
    def command(self) -> str:
        """`ExecStart` 的完整值（`%h` 占位原样保留）。"""
        args = " ".join(self.exec_args)
        return f"{CMD_PREFIX} {ENTRY}" + (f" {args}" if args else "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "market": self.market,
            "timer": self.timer_file,
            "service": self.unit_file,
            "on_calendar": self.on_calendar,
            "exec": self.command,
            "timeout_start_sec": self.timeout_start_sec,
            "nice": self.nice,
            "log": self.log,
        }


_REQUIRED = ("strategy", "timer", "service", "on_calendar")
_BOOL_TRUE = ("1", "true", "yes", "on", "y")
_MARKETS = ("cn", "hk", "us")


def _as_bool(raw_value: Any, default: bool = True) -> bool:
    if raw_value is None:
        return default
    if isinstance(raw_value, bool):
        return raw_value
    return str(raw_value).strip().lower() in _BOOL_TRUE


def _as_int(raw_value: Any, default: int = 0) -> int:
    if raw_value is None or raw_value == "":
        return default
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        raise SystemExit(f"[trigger] 需要整数，收到 {raw_value!r}") from None


def load(path: Optional[str] = None) -> Tuple[Trigger, ...]:
    """读 `predict/trigger.yaml` → `Trigger` 元组；缺字段/非法值**直接失败**，不静默跳过。

    为什么不给缺省值兜底：一条触发声明缺 `on_calendar` 等于「这条策略永远不跑」，
    静默跳过会让它从告警里消失。宁可让 smoke 与 `trigger-list` 立刻报错。
    """
    from common.util.io import load_yaml

    fp = path or os.path.join(_ws(), PATH)
    if not os.path.exists(fp):
        raise SystemExit(f"[trigger] 触发声明缺失：{fp}")
    doc = load_yaml(fp) or {}
    if not isinstance(doc, Mapping):
        raise SystemExit(f"[trigger] {fp} 顶层必须是映射，实际 {type(doc).__name__}")
    raw = doc.get("triggers")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise SystemExit(f"[trigger] {fp} 的 triggers 必须是非空列表")

    out: List[Trigger] = []
    seen = set()
    for i, rec in enumerate(raw, 1):
        if not isinstance(rec, Mapping):
            raise SystemExit(f"[trigger] {fp} 第 {i} 条必须是映射")
        miss = [k for k in _REQUIRED if not str(rec.get(k) or "").strip()]
        if miss:
            raise SystemExit(f"[trigger] {fp} 第 {i} 条缺字段 {miss}（必填：{list(_REQUIRED)}）")
        mkt = str(rec.get("market") or "cn").strip().lower()
        if mkt not in _MARKETS:
            raise SystemExit(f"[trigger] {fp} 第 {i} 条 market={mkt!r} 不在 {list(_MARKETS)}")
        args = rec.get("exec_args") or ()
        if isinstance(args, str):
            args = tuple(args.split())
        trigger_item = Trigger(
            strategy=str(rec["strategy"]).strip(),
            timer=str(rec["timer"]).strip(),
            service=str(rec["service"]).strip(),
            on_calendar=str(rec["on_calendar"]).strip(),
            market=mkt,
            persistent=_as_bool(rec.get("persistent"), True),
            accuracy_sec=str(rec.get("accuracy_sec") or "1min").strip(),
            randomized_delay_sec=_as_int(rec.get("randomized_delay_sec"), 0),
            exec_args=tuple(str(a) for a in args),
            timeout_start_sec=_as_int(rec.get("timeout_start_sec"), 0),
            nice=_as_int(rec.get("nice"), 0),
            log=str(rec.get("log") or "").strip(),
            description=str(rec.get("description") or "").strip(),
            doc=str(rec.get("doc") or "").strip(),
        )
        key = (trigger_item.timer, trigger_item.service)
        if key in seen:
            raise SystemExit(f"[trigger] {fp} 第 {i} 条重复声明 unit {key}")
        seen.add(key)
        out.append(trigger_item)
    return tuple(out)


def describe(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """渲染成可打印清单（`scripts/fetch.py trigger-list` 用）。"""
    return [trigger_item.to_dict() for trigger_item in load(path)]


# --------------------------------------------------------------------------- #
# 二、渲染（预览；不写盘）
# --------------------------------------------------------------------------- #
def render(trigger_item: Trigger) -> Tuple[str, str]:
    """→ `(service 文本, timer 文本)`；用于人工对照与重建，**本模块不写盘**。"""
    log = trigger_item.log or "<log/inference_xxx.log>"
    out = "append:%h/retail-ashare-quant/" + log
    service = "\n".join([
        "[Unit]",
        f"Description={trigger_item.description or trigger_item.strategy}",
        f"# 文档见 {trigger_item.doc or 'docs/01_运维/运维与运行手册.md §1.2'}",
        f"# {_MARK}",
        "",
        "[Service]",
        "Type=oneshot",
        "WorkingDirectory=%h/retail-ashare-quant",
        "Environment=PYTHONUNBUFFERED=1",
        f"ExecStart={trigger_item.command}",
        f"StandardOutput={out}",
        f"StandardError={out}",
        f"TimeoutStartSec={trigger_item.timeout_start_sec}",
        f"Nice={trigger_item.nice}",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ])
    timer = "\n".join([
        "[Unit]",
        f"Description=触发 {trigger_item.strategy}（{trigger_item.market}）",
        f"# {_MARK}",
        "",
        "[Timer]",
        f"OnCalendar={trigger_item.on_calendar}",
        f"Persistent={'true' if trigger_item.persistent else 'false'}",
        f"AccuracySec={trigger_item.accuracy_sec}",
        f"RandomizedDelaySec={trigger_item.randomized_delay_sec}",
        f"Unit={trigger_item.unit_file}",
        "",
        "[Install]",
        "WantedBy=timers.target",
        "",
    ])
    return service, timer


# --------------------------------------------------------------------------- #
# 三、与磁盘 unit 的逐字段校验（smoke 第 22 项）
# --------------------------------------------------------------------------- #
def _rel(fp: str, ws: str) -> str:
    return os.path.relpath(fp, ws).replace(os.sep, "/")


def _read_ini(fp: str) -> configparser.RawConfigParser:
    """读 systemd unit（保留键大小写：`OnCalendar` 与 `oncalendar` 不是一回事）。"""
    cp = configparser.RawConfigParser(strict=False)
    cp.optionxform = str                      # type: ignore[assignment]
    with open(fp, encoding="utf-8") as file_handle:
        cp.read_file(file_handle)
    return cp


def _section(cp: configparser.RawConfigParser, name: str) -> Dict[str, str]:
    if not cp.has_section(name):
        return {}
    return {k: str(raw_value) for k, raw_value in cp.items(name)}


def _check_service(ws: str, trigger_item: Trigger) -> List[str]:
    fp = os.path.join(ws, DEPLOY_DIR, trigger_item.unit_file)
    if not os.path.exists(fp):
        return [f"缺 {DEPLOY_DIR}/{trigger_item.unit_file}（按 predict/trigger.yaml 的 {trigger_item.service} 重建）"]
    svc = _section(_read_ini(fp), "Service")
    rel, errs = f"{DEPLOY_DIR}/{trigger_item.unit_file}", []

    exec_start = str(svc.get("ExecStart") or "")
    match_obj = _EXEC_RE.search(exec_start)
    if not match_obj:
        errs.append(f"{rel}: ExecStart 不是 `... python {ENTRY} ...` → {exec_start!r}")
    else:
        got = match_obj.group(1).strip()
        want = " ".join(trigger_item.exec_args)
        if got != want:
            errs.append(f"{rel}: ExecStart 参数 {got!r} ≠ trigger.yaml {want!r}"
                        f"（策略改名/换参数时两边必须同步）")

    if trigger_item.timeout_start_sec and str(svc.get("TimeoutStartSec") or "") != str(trigger_item.timeout_start_sec):
        errs.append(f"{rel}: TimeoutStartSec={svc.get('TimeoutStartSec')!r} ≠ "
                    f"trigger.yaml {trigger_item.timeout_start_sec}")
    if trigger_item.nice and str(svc.get("Nice") or "") != str(trigger_item.nice):
        errs.append(f"{rel}: Nice={svc.get('Nice')!r} ≠ trigger.yaml {trigger_item.nice}")
    if trigger_item.log:
        for key in ("StandardOutput", "StandardError"):
            config_value = str(svc.get(key) or "")
            if not config_value.endswith(trigger_item.log):
                errs.append(f"{rel}: {key}={config_value!r} 未指向 trigger.yaml 的 log={trigger_item.log!r}")
    return errs


def _check_timer(ws: str, trigger_item: Trigger) -> List[str]:
    fp = os.path.join(ws, DEPLOY_DIR, trigger_item.timer_file)
    if not os.path.exists(fp):
        return [f"缺 {DEPLOY_DIR}/{trigger_item.timer_file}（按 predict/trigger.yaml 的 {trigger_item.timer} 重建）"]
    tm = _section(_read_ini(fp), "Timer")
    rel, errs = f"{DEPLOY_DIR}/{trigger_item.timer_file}", []

    got_cal = " ".join(str(tm.get("OnCalendar") or "").split())
    want_cal = " ".join(trigger_item.on_calendar.split())
    if got_cal != want_cal:
        errs.append(f"{rel}: OnCalendar={got_cal!r} ≠ trigger.yaml {want_cal!r}"
                    f"（时点错了当天就不出信号）")
    if _as_bool(tm.get("Persistent"), False) != trigger_item.persistent:
        errs.append(f"{rel}: Persistent={tm.get('Persistent')!r} ≠ "
                    f"trigger.yaml {'true' if trigger_item.persistent else 'false'}")
    if str(tm.get("AccuracySec") or "") != trigger_item.accuracy_sec:
        errs.append(f"{rel}: AccuracySec={tm.get('AccuracySec')!r} ≠ "
                    f"trigger.yaml {trigger_item.accuracy_sec!r}")
    if str(tm.get("RandomizedDelaySec") or "") != str(trigger_item.randomized_delay_sec):
        errs.append(f"{rel}: RandomizedDelaySec={tm.get('RandomizedDelaySec')!r} ≠ "
                    f"trigger.yaml {trigger_item.randomized_delay_sec}")
    if str(tm.get("Unit") or "") != trigger_item.unit_file:
        errs.append(f"{rel}: Unit={tm.get('Unit')!r} ≠ trigger.yaml {trigger_item.unit_file!r}")
    return errs


def _hhmm_seconds(text: str) -> Optional[int]:
    """`HH:MM` / `HH:MM:SS` → 当日秒数；认不出 / 越界返回 None。"""
    match_obj = _HHMM_RE.match(str(text or "").strip())
    if not match_obj:
        return None
    hh, mm, ss = int(match_obj.group(1)), int(match_obj.group(2)), int(match_obj.group(3) or 0)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    return hh * 3600 + mm * 60 + ss


def _oncalendar_earliest(expr: str) -> Optional[int]:
    """`OnCalendar` 里**最早**的时刻（当日秒数）；解析不出时刻返回 None。

    只取时刻、不解析日期：本仓库的触发声明都是「每天 / 每周几 + 一个时刻」。
    声明里出现多个时刻时按「最早的也必须 >= 就绪时间」判（最保守，不给漏检口子）。
    """
    secs = [second_value for second_value in (_hhmm_seconds(match_obj.group(0)) for match_obj in _CLOCK_RE.finditer(str(expr or "")))
            if second_value is not None]
    return min(secs) if secs else None


def data_ready_times() -> Tuple[Dict[str, str], List[str]]:
    """读 `config/inference/data_ready.yaml::markets.*.data_ready_at`。

    → `({market: "HH:MM"}, 问题清单)`；文件缺失 / 段缺失 / 值非法都进问题清单（不静默跳过）。
    """
    from common.util import params as util_params

    try:
        config_dict = util_params.load(DATA_READY_FILE) or {}
    except SystemExit as e:                              # 文件缺失 / 非法 YAML
        return {}, [str(e)]
    markets = config_dict.get("markets") if isinstance(config_dict, Mapping) else None
    if not isinstance(markets, Mapping) or not markets:
        return {}, [f"config/{DATA_READY_FILE} 缺 markets 段"
                    f"（每个进推理的市场都要有 data_ready_at）"]
    out: Dict[str, str] = {}
    errs: List[str] = []
    for mkt, rec in markets.items():
        key = str(mkt or "").strip().lower()
        config_value = (str((rec or {}).get("data_ready_at") or "").strip()
               if isinstance(rec, Mapping) else "")
        if _hhmm_seconds(config_value) is None:
            errs.append(f"config/{DATA_READY_FILE}: markets.{key}.data_ready_at={config_value!r} "
                        f"必须是 \"HH:MM\"（北京时间）")
            continue
        out[key] = config_value
    return out, errs


def _check_ready_time(trigger_item: Trigger, ready: Mapping[str, str]) -> List[str]:
    """判据 5：起跑时点不得早于该市场的数据就绪时间。"""
    want = ready.get(str(trigger_item.market or "").strip().lower())
    if not want:
        return [f"predict/trigger.yaml: {trigger_item.timer} 的 market={trigger_item.market!r} 在 "
                f"config/{DATA_READY_FILE} 的 markets 里没有 data_ready_at"
                f"（新增市场必须补一行，不给隐形缺省）"]
    start = _oncalendar_earliest(trigger_item.on_calendar)
    if start is None:
        return [f"predict/trigger.yaml: {trigger_item.timer} 的 OnCalendar={trigger_item.on_calendar!r} 解析不出时刻，"
                f"无法校验是否早于 {trigger_item.market} 数据就绪时间 {want}"]
    if start < (_hhmm_seconds(want) or 0):
        return [f"{DEPLOY_DIR}/{trigger_item.timer_file}: OnCalendar={trigger_item.on_calendar!r} 早于 "
                f"{trigger_item.market} 数据就绪时间 {want}（北京时间）——那时当天最新行情还没发布，"
                f"跑起来也必然判 failed；把时点改到 {want} 之后"]
    return []


def check_units(base: Optional[str] = None, *,
                check_predict_dir: bool = True) -> List[str]:
    """触发声明 ⇄ `deploy/systemd/` 的双向一致性；返回差异清单（空 = 一致）。

    六条判据：
      1. 每条声明的 `.service` / `.timer` 都存在，且关键字段一致（时点 / Unit / ExecStart /
         超时 / Nice / 日志路径 / 三个 Timer 参数）；
      2. `deploy/systemd/` 下没有「没被声明」的 `quant-inference-*` unit（防漏管）；
      3. `exec_args` 里的 `--strategy` 与 `strategy` 字段一致（防手抄错）；
      4. `strategy` 目录下存在 `predict.yaml`（策略下线后忘改 trigger 会在这里红）；
      5. **起跑时点 >= 该市场数据就绪时间**（`config/inference/data_ready.yaml::markets.*`）——
         早于它就是「数据还没发布就去跑」；
      6. **无参触发必须指向默认策略**（`discover.DEFAULT_STRATEGY`）——无参跑的是写死的那条，
         与 trigger 声明的 `strategy` 不一致会让线上跑错策略。
    """
    ws = base or _ws()
    errs: List[str] = []
    declared = set()
    try:
        triggers = load(os.path.join(ws, PATH))
    except SystemExit as e:
        return [str(e)]

    from .discover import DEFAULT_STRATEGY

    ready, ready_errs = data_ready_times()
    errs += ready_errs

    for trigger_item in triggers:
        declared |= {trigger_item.timer, trigger_item.service}
        errs += _check_service(ws, trigger_item)
        errs += _check_timer(ws, trigger_item)

        args = list(trigger_item.exec_args)
        if "--strategy" in args:
            strategy_arg_index = args.index("--strategy")
            config_value = args[strategy_arg_index + 1] if strategy_arg_index + 1 < len(args) else ""
            if config_value != trigger_item.strategy:
                errs.append(f"predict/trigger.yaml: {trigger_item.timer} 的 exec_args --strategy={config_value!r}"
                            f" ≠ strategy={trigger_item.strategy!r}")
        elif args:
            errs.append(f"predict/trigger.yaml: {trigger_item.timer} 有 exec_args 但没 --strategy，"
                        f"无法确定跑哪条策略")
        else:
            # 无参 = 跑写死的默认策略（`python predict.py` 不带 `--strategy`）
            if trigger_item.strategy != DEFAULT_STRATEGY:
                errs.append(
                    f"predict/trigger.yaml: {trigger_item.timer} 无参触发但 strategy={trigger_item.strategy!r} "
                    f"≠ 默认策略 {DEFAULT_STRATEGY!r}——无参跑的是写死的那条"
                    f"（src/inference/discover.py::DEFAULT_STRATEGY）；"
                    f"要么改成 exec_args: [\"--strategy\", {trigger_item.strategy!r}]，要么改默认策略名")
        errs += _check_ready_time(trigger_item, ready)
        if check_predict_dir:
            fp = os.path.join(ws, "predict", trigger_item.strategy, "predict.yaml")
            if not os.path.exists(fp):
                errs.append(f"predict/trigger.yaml: {trigger_item.timer} 指向的策略目录不存在"
                            f"（predict/{trigger_item.strategy}/predict.yaml）")

    deploy_path = os.path.join(ws, DEPLOY_DIR)
    if os.path.isdir(deploy_path):
        for fn in sorted(os.listdir(deploy_path)):
            stem, ext = os.path.splitext(fn)
            if ext in (".service", ".timer") and stem.startswith("quant-inference-"):
                if stem not in declared:
                    errs.append(f"{DEPLOY_DIR}/{fn} 未在 predict/trigger.yaml 声明"
                                f"（会成为没人管的定时任务）")
    return errs
