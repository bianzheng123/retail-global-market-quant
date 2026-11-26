# -*- coding: utf-8 -*-
"""history：**只读**历史产物，供邮件/HTML 做「调仓变化」与「在线 IC」两块展示。

## 为什么单独一层

1. `orchestrator` 是**无副作用内核**（不落盘 / 不打印 / 不发信），不能往里塞读盘逻辑；
2. `src/rendering/` 是中立层，**不得 import 任何业务包**（否则反向依赖，smoke 第 19 项判红），
   所以「读归档 + 算 diff」必须留在 `src/inference/`，payload 只传纯数据；
3. `report.py` 负责「业务对象 → payload」映射，读盘细节放本模块便于单测（`test/inference/test_history.py`）。

## 数据源（三处，都是已有产物，**不新建文件**）

| 用途 | 路径 | 谁写 |
|---|---|---|
| 调仓日持仓对比 | `predict/<策略>/result/signal_<asof>.json` | `inference/output.py::signal_path` |
| 候选股（池内全量打分） | `predict/<策略>/result/candidates_<asof>.json` | `equity_selection/multifactor/predict/predict.py::run_live` → `output.write_artifacts`（2026-11-13 起） |
| 在线 IC 全因子快照 | `predict/<策略>/result/live_ic/summary_latest.json` | `equity_selection/multifactor/predict/ic.py::run_ic` |

## 时点纪律（硬约束）

**只读 `asof < 当前信号 asof` 的归档**：`scripts/predict_replay.py --date` 走同一条渲染路径，
不截断等于把「当时还不存在的归档」写进历史页。截断在 `load_archive(before=)` 内部完成，
不靠调用方自觉。在线 IC 快照同理：`through > 当前信号日` 时整块跳过（`load_live_ic(asof=)`）。

## 「调仓日持股」的口径（2026-11-13 用户确认）

周频执行日是周一开盘，**实盘持有的是上周五（执行日前最后一个交易日）收盘算出的那套**，所以：

* 最近调仓日持股 = 归档中 `asof < 最近执行日` 的最近一份；
* 上一调仓日持股 = 归档中 `asof < 上一个执行日` 的最近一份；
* 该信号日归档缺失（那天没跑 predict）→ 退化为执行日当天归档并追加一条 note；
* 连执行日归档也没有 → `ok=False` + 明确文案，**不编造数字**。

## 降级原则

任何一步失败只降级成 `notes` 里的一句话（`ok=False`），**绝不抛异常阻断发信**——
「对比算不出来」远小于「今天没收到信号邮件」的代价。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from common.util.io import load_json

from .contract import StrategySignal

#: 归档最多读几份。月频两次调仓间隔约 21 个交易日、双周约 10 天，120 份约半年，
#: 足够同时命中「本次调仓信号快照 + 上一次调仓信号快照」；单份 4~5 KB，读盘毫秒级。
_MAX_ARCHIVE = 120


def _result_dir(result_dir: str) -> str:
    """策略目录 → 归档目录（`predict/<策略>/result`）。"""
    return os.path.join(str(result_dir or ""), "result")


def _archive_files(result_dir: str) -> List[str]:
    """`signal_<asof>.json` 文件名列表（按 asof 倒序；忽略 `live_holdings.json` 等）。"""
    dir_path = _result_dir(result_dir)
    try:
        names = [n for n in os.listdir(dir_path)
                 if n.startswith("signal_") and n.endswith(".json")]
    except OSError:
        return []
    out = []
    for n in names:
        day = n[len("signal_"):-len(".json")]
        if len(day) == 8 and day.isdigit():
            out.append((day, os.path.join(dir_path, n)))
    out.sort(key=lambda item: item[0], reverse=True)
    return [path_text for _d, path_text in out]


def load_archive(result_dir: str, *, before: str = "",
                 limit: int = _MAX_ARCHIVE) -> List[StrategySignal]:
    """读逐日信号归档，**只保留 `asof < before` 的**，按 asof **升序**返回。

    `before` 为空则不截断（仅调试用）；正式链路必须传当前信号的 `asof`。
    `status == failed` 的归档跳过（失败没有可信持仓）；`stale` 保留，因为它确实算出了持仓。
    """
    sigs: List[StrategySignal] = []
    for path in _archive_files(result_dir)[:int(limit)]:
        day = os.path.basename(path)[len("signal_"):-len(".json")]
        if before and day >= str(before):
            continue
        try:
            raw = load_json(path, None)
            if not isinstance(raw, dict):
                continue
            sig = StrategySignal.from_dict(raw)
        except Exception:                                    # noqa: BLE001  单份坏档不影响其余
            continue
        if sig.status == "failed" or not sig.holdings:
            continue
        sig.asof = str(sig.asof or day)
        sigs.append(sig)
    sigs.sort(key=lambda signal_item: signal_item.asof)
    return sigs


# --------------------------------------------------------------------------- #
# 执行日 / 信号日定位
# --------------------------------------------------------------------------- #
def _execution_days(mode: str) -> List[str]:
    """该市场该周期的执行日列表（与 `predict.rebalance_days_list` 同一实现）。"""
    if not mode:
        return []
    try:
        from .s4_position import _cn_trade_days

        days = [str(dir_path) for dir_path in (_cn_trade_days() or [])]
        if not days:
            return []
        from validation.backtest.calendar import execution_days

        return [str(dir_path) for dir_path in execution_days(days, mode)]
    except Exception:                                        # noqa: BLE001  日历不可用 → 退化
        return []


def _exec_pair(sig: StrategySignal) -> Dict[str, str]:
    """当前信号对应的「最近执行日 / 上一个执行日」。

    今日是执行日 → 最近执行日 = 今日 `asof`，上一个 = `rebalance.prev_rebalance`；
    否则最近执行日 = `rebalance.prev_rebalance`，上一个由执行日序列回退一位。
    """
    rb = dict(sig.rebalance or {})
    mode = str(rb.get("mode") or "")
    cur = str(sig.asof if sig.is_rebalance else (rb.get("prev_rebalance") or ""))
    prev = str(rb.get("prev_rebalance") or "") if sig.is_rebalance else ""
    if cur and (not prev or prev >= cur):
        execs = [dir_path for dir_path in _execution_days(mode) if dir_path < cur]
        if execs:
            prev = execs[-1]
    return {"mode": mode, "cur": cur, "prev": prev}


def _snapshot(sig: StrategySignal, exec_day: str) -> Dict[str, Any]:
    """一条归档信号 → 持仓快照（diff 的输入结构）。"""
    holdings = [{"rank": int(h.rank), "code": str(h.code), "name": str(h.name or ""),
                 "position": float(h.position), "score": h.score}
                for h in sig.holdings]
    return {"asof": sig.asof, "exec_day": str(exec_day), "n": len(holdings),
            "stock_weight": sig.stock_weight, "status": sig.status,
            "holdings": holdings}


def _pick(archive: List[StrategySignal], exec_day: str,
          note_bucket: List[str], *, label: str) -> Optional[Dict[str, Any]]:
    """在归档里为某个执行日挑「信号日快照」（`asof < 执行日` 的最近一份）。"""
    if not exec_day:
        return None
    before = [signal_item for signal_item in archive if signal_item.asof < str(exec_day)]
    if before:
        return _snapshot(before[-1], exec_day)
    same = [signal_item for signal_item in archive if signal_item.asof == str(exec_day)]
    if same:
        note_bucket.append(f"{label}：信号日 {exec_day} 之前无归档，已用执行日当天归档代替")
        return _snapshot(same[-1], exec_day)
    return None


# --------------------------------------------------------------------------- #
# 持仓 diff
# --------------------------------------------------------------------------- #
def diff_holdings(base: Optional[Dict[str, Any]], other: Optional[Dict[str, Any]], *,
                  kind: str, notes: Optional[List[str]] = None) -> Dict[str, Any]:
    """两个持仓快照的**完整 diff**（`base` = 前一期、`other` = 后一期）。

    返回结构固定（HTML 与纯文本共用，纯 JSON 可序列化）：
    `kind / ok / base / other / n_delta / n_added / n_removed / added / removed /
    kept / stock_weight / notes`。渲染层只读这些键。

    `rebalance_change()` 会在返回值上另挂 `target` / `previous`（最近 / 上一调仓日的
    完整持仓快照），供邮件的「当前应持持仓」一节使用；`model_drift()` 不挂。
    """
    out_notes: List[str] = list(notes or [])
    empty: Dict[str, Any] = {
        "kind": str(kind), "ok": False,
        "base": None, "other": None,
        "n_delta": None, "n_added": 0, "n_removed": 0,
        "added": [], "removed": [], "kept": [],
        "stock_weight": {"base": None, "other": None, "delta": None},
        "notes": out_notes,
    }
    if not base or not other:
        if not out_notes:
            out_notes.append("缺少可比对的持仓快照")
        return empty

    b = {str(h["code"]): h for h in (base.get("holdings") or [])}
    o = {str(h["code"]): h for h in (other.get("holdings") or [])}
    added = [dict(o[code_text]) for code_text in o if code_text not in b]
    removed = [dict(b[code_text]) for code_text in b if code_text not in o]
    kept = []
    for code_text in o:
        if code_text not in b:
            continue
        prev_rank, rank = int(b[code_text].get("rank") or 0), int(o[code_text].get("rank") or 0)
        prev_pos = float(b[code_text].get("position") or 0.0)
        pos = float(o[code_text].get("position") or 0.0)
        kept.append({"code": code_text, "name": str(o[code_text].get("name") or b[code_text].get("name") or ""),
                     "prev_rank": prev_rank, "rank": rank, "rank_delta": rank - prev_rank,
                     "prev_position": prev_pos, "position": pos,
                     "position_delta": pos - prev_pos,
                     "prev_score": b[code_text].get("score"), "score": o[code_text].get("score")})
    added.sort(key=lambda h: int(h.get("rank") or 0))
    removed.sort(key=lambda h: int(h.get("rank") or 0))
    kept.sort(key=lambda h: h["rank"])

    def _sw(snap: Any) -> Any:
        value = snap.get("stock_weight")
        return None if value is None else float(value)

    sw_b, sw_o = _sw(base), _sw(other)
    delta = None if (sw_b is None or sw_o is None) else sw_o - sw_b
    return {
        "kind": str(kind), "ok": True,
        "base": {k: base.get(k) for k in ("asof", "exec_day", "n", "stock_weight", "status")},
        "other": {k: other.get(k) for k in ("asof", "exec_day", "n", "stock_weight", "status")},
        "n_delta": int(other.get("n") or 0) - int(base.get("n") or 0),
        "n_added": len(added), "n_removed": len(removed),
        "added": added, "removed": removed, "kept": kept,
        "stock_weight": {"base": sw_b, "other": sw_o, "delta": delta},
        "notes": out_notes,
    }


# --------------------------------------------------------------------------- #
# 两块对外接口
# --------------------------------------------------------------------------- #
def rebalance_change(result_dir: str, sig: StrategySignal) -> Dict[str, Any]:
    """**最近调仓日持股 vs 上一调仓日持股**（信号日口径）。"""
    notes: List[str] = []
    try:
        pair = _exec_pair(sig)
        if sig.is_rebalance is None or not pair.get("mode"):
            notes.append("该策略没有固定调仓日（每日或不适用），不做调仓日对比")
            return diff_holdings(None, None, kind="rebalance_change", notes=notes)
        archive = load_archive(result_dir, before=sig.asof)
        if not archive:
            notes.append("首次运行，暂无对比基准（还没有历史归档）")
            return diff_holdings(None, None, kind="rebalance_change", notes=notes)
        cur = _pick(archive, pair["cur"], notes, label="最近调仓日")
        prev = _pick(archive, pair["prev"], notes, label="上一调仓日")
        if cur is None:
            notes.append(f"最近调仓执行日 {pair['cur'] or '—'} 没有归档，无法给出调仓日持股")
        elif prev is None:
            notes.append(f"上一调仓执行日 {pair['prev'] or '—'} 没有归档，仅 1 次调仓记录，暂无可比上一期")
        out = diff_holdings(prev, cur, kind="rebalance_change", notes=notes)
        # 渲染层还要「当前该持有什么」：把最近/上一调仓日的完整持仓一并带走，
        # 否则邮件第四节只能在「今日 top N」与「归档持仓」之间二选一，口径会错。
        out["target"] = cur
        out["previous"] = prev
        return out
    except Exception as e:                                   # noqa: BLE001  绝不阻断发信
        return diff_holdings(None, None, kind="rebalance_change",
                             notes=[f"调仓日对比计算失败：{type(e).__name__}: {e}"])


def model_drift(result_dir: str, sig: StrategySignal) -> Dict[str, Any]:
    """**今日模型 top N vs 最近调仓日持股**（预示下次调仓会换掉谁）。"""
    notes: List[str] = []
    try:
        if sig.is_rebalance:
            notes.append("今日即调仓日，本次目标见「调仓日持仓变化」一节（不重复罗列）")
            return diff_holdings(None, None, kind="drift", notes=notes)
        pair = _exec_pair(sig)
        if sig.is_rebalance is None or not pair.get("mode"):
            notes.append("该策略没有固定调仓日（每日或不适用），不做 top N 漂移对比")
            return diff_holdings(None, None, kind="drift", notes=notes)
        archive = load_archive(result_dir, before=sig.asof)
        base = _pick(archive, pair["cur"], notes, label="最近调仓日")
        if base is None:
            notes.append(f"最近调仓执行日 {pair['cur'] or '—'} 没有归档，无法对比今日 top N")
            return diff_holdings(None, None, kind="drift", notes=notes)
        today = {"asof": sig.asof, "exec_day": "", "n": sig.n_holdings(),
                 "stock_weight": sig.stock_weight, "status": sig.status,
                 "holdings": [{"rank": int(h.rank), "code": str(h.code),
                               "name": str(h.name or ""), "position": float(h.position),
                               "score": h.score} for h in sig.holdings]}
        return diff_holdings(base, today, kind="drift", notes=notes)
    except Exception as e:                                   # noqa: BLE001
        return diff_holdings(None, None, kind="drift",
                             notes=[f"今日 top N 对比计算失败：{type(e).__name__}: {e}"])


# --------------------------------------------------------------------------- #
# 在线 IC 快照
# --------------------------------------------------------------------------- #
def _ic_path(result_dir: str) -> str:
    return os.path.join(_result_dir(result_dir), "live_ic", "summary_latest.json")


def load_candidates(result_dir: str, asof: str = "") -> Dict[str, Any]:
    """读某期「当日池内全部可打分成员」：`result/candidates_<asof>.json`（2026-11-13 起）。

    这份产物由多因子线 `predict()` 在 `WeightResult.artifacts` 里声明、`output.write_artifacts`
    按信号日归档，内容是 `{asof, pool, n, rows[*]{rank/code/name/score}}`——`rank` 是**池内名次**，
    不含任何全市场口径（池定义固定，不扩到全市场，2026-11-13 用户口径）。
    邮件「五、调仓日候选股」「六、今日模型候选股」两节都只读它，**不重算**（重算会引入
    「邮件里的池」与「当时真实跑的池」不同源的风险，且 7s/次）。

    返回 `ok / asof / pool / n / rows / notes`；缺失（功能上线前的期次 / `failed` 不写产物）
    时 `ok=False` 并给一句人话原因，**不抛异常**（「没有候选股可展示」远小于「今天没邮件」）。
    """
    out: Dict[str, Any] = {"ok": False, "asof": str(asof or ""), "pool": "", "n": 0,
                           "rows": [], "notes": []}
    day = str(asof or "")
    if not day:
        out["notes"].append("不知道该读哪一期的候选股（没有信号日）")
        return out
    path = os.path.join(_result_dir(result_dir), f"candidates_{day}.json")
    if not os.path.exists(path):
        out["notes"].append(
            f"该期没有归档候选股（result/candidates_{day}.json 缺失；候选股归档 2026-11-13 起才有）")
        return out
    try:
        raw = load_json(path, None)
    except Exception as e:                                   # noqa: BLE001
        out["notes"].append(f"读候选股归档失败：{type(e).__name__}: {e}")
        return out
    if not isinstance(raw, dict):
        out["notes"].append("候选股归档格式非法（不是 JSON 对象）")
        return out
    rows = [dict(row_item) for row_item in (raw.get("rows") or [])]
    out.update({"ok": bool(rows), "pool": str(raw.get("pool") or ""),
                "n": int(raw.get("n") or len(rows)), "rows": rows})
    if not rows:
        out["notes"].append("候选股归档里没有任何行（当日池为空？）")
    return out


def load_live_ic(result_dir: str, *, asof: str = "") -> Dict[str, Any]:
    """读 `result/live_ic/summary_latest.json`（`ic.py::run_ic` 每日落盘），**不重算 IC**。

    返回 `ok / through / forward_days / windows / pct_threshold / neg_streak /
    n_factors / n_alert / rows / notes`；`rows` 每个因子一行（告警排前），字段由
    `predict/ic.py::summarize_latest` 决定：`ic_last / ic_roll{w} / icir{w} / pct{w} /
    neg_streak / last3 / alert`（`icir{w}` 2026-11-13 加入，窗口 IC 的 `mean/std(ddof=1)`）。

    前视保护：`through > asof` 时整块跳过——`predict_replay --date` 复现历史日时，
    这份快照含信号日之后的数据，不能当作那天的口径展示。
    """
    out: Dict[str, Any] = {
        "ok": False, "through": "", "forward_days": None, "windows": [],
        "pct_threshold": None, "neg_streak": None,
        "n_factors": 0, "n_alert": 0, "rows": [], "notes": [],
    }
    path = _ic_path(result_dir)
    if not os.path.exists(path):
        out["notes"].append("该策略未生成在线 IC 产物（result/live_ic/summary_latest.json 缺失）")
        return out
    try:
        raw = load_json(path, None)
    except Exception as e:                                   # noqa: BLE001
        out["notes"].append(f"读在线 IC 快照失败：{type(e).__name__}: {e}")
        return out
    if not isinstance(raw, dict):
        out["notes"].append("在线 IC 快照格式非法（不是 JSON 对象）")
        return out

    through = str(raw.get("through") or "")
    if asof and through and through > str(asof):
        out["through"] = through
        out["notes"].append(
            f"在线 IC 数据截至 {through}，晚于本页信号日 {asof}，已跳过"
            "（复现历史日不引用信号日之后的数据）")
        return out

    rows = [dict(row_item) for row_item in (raw.get("summary") or [])]
    rows.sort(key=lambda row_item: (0 if row_item.get("alert") else 1, str(row_item.get("factor_id") or "")))
    out.update({
        "ok": bool(rows),
        "through": through,
        "forward_days": raw.get("forward_days"),
        "windows": list(raw.get("windows") or []),
        "pct_threshold": raw.get("pct_threshold"),
        "neg_streak": raw.get("neg_streak"),
        "n_factors": int(raw.get("n_factors") or len(rows)),
        "n_alert": int(raw.get("n_alert") or sum(1 for row_item in rows if row_item.get("alert"))),
        "rows": rows,
    })
    if not rows:
        out["notes"].append("在线 IC 快照里没有任何因子行")
    return out


__all__ = [
    "load_archive", "diff_holdings", "rebalance_change", "model_drift",
    "load_candidates", "load_live_ic",
]
