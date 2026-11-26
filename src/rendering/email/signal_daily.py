# -*- coding: utf-8 -*-
"""signal_daily：**每日收盘信号**邮件的纯文本正文（**一封只讲一个策略**）。

来源：2026-11-11 从 `inference/report.py::render_text` 迁入（编排层只留「信号 → payload」映射）；
2026-11-13 改单策略 + 两态（成功/失败），并新增两块持仓对比、**两节候选股**（调仓日那期 /
今日模型）与末尾在线 IC 节。

本模块**只吃纯数据**，不认识 `RunReport` / `StrategySignal`——那样会让渲染层反接编排层，
既循环 import，也破坏中立层边界（`scripts/smoke.py` 第 19 项）。

## payload 契约（单策略）

```python
{
  "run_date": "20261113",                 # 运行日
  "params_source": "config/inference/data_ready.yaml",
  "signal": {
      "strategy": "A股_低流动池_M3_三因子_周频10只", "market": "cn",
      "status": "ok" | "failed",          # 2026-11-13 起只有两态（没有 stale）
      "asof": "20261113", "latest_trade_day": "20261113",
      "is_rebalance": True,               # None = 该策略无固定换仓日
      "stock_weight": 0.95, "cash_weight": 0.05,
      "rebalance": {"prev_rebalance": "20261109", "next_rebalance": "20261116",
                    "next_rebalance_estimated": False},
      "error": "",                        # failed 才有内容
      "failure_kind": "",                 # failed 才有：no_signal / scope / contract / entry
      "prev_advice": {"asof": "", "sent_at": ""},   # failed 才有：上期建议证据（可能为空）
      "notes": ["…"],
      "holdings": [{"rank": 1, "code": "000001.SZ", "name": "平安银行",
                    "score": 0.123456, "position": 0.25, "level": 2}],
      # 以下三块由 `inference/history.py` 提供，缺失时传 None：
      "rebalance_change": {"ok": True, "base": {...}, "other": {...}, "target": {...},
                           "added": [...], "removed": [...], "kept": [...],
                           "stock_weight": {...}, "notes": [...]},
      "drift": {…同结构…},
      # 候选股（2026-11-13）：`candidates` = 今日这期，`rebalance_change.candidates` = 调仓日那期，
      # 同结构 `{ok, asof, pool, n, rows[*]{rank/code/name/score}, notes}`；
      # rows = 该期**池内全部可打分成员**（按池内打分降序），不是持仓；`rank` 就是**池内名次**，
      # 不存在也不展示任何「全市场名次」（池定义固定，不扩到全市场）。
      "candidates": {"ok": True, "asof": "20261113", "pool": "小市值低流动指数（…）", "n": 348,
                     "rows": [{"rank": 1, "code": "300621.SZ", "name": "维业股份",
                               "score": 2.192979}], "notes": []},
      "live_ic": {"ok": True, "through": "20261111", "forward_days": 5, "windows": [60, 120],
                  "pct_threshold": 0.2, "neg_streak": 3, "n_factors": 1, "n_alert": 1,
                  "rows": [{"factor_id": "small_cap_total_mv", "ic_last": 0.14, "ic_roll60": 0.01,
                            "pct60": 0.12, "ic_roll120": -0.01, "pct120": 0.01,
                            "neg_streak": 0, "last3": "+0.06 +0.30 +0.14", "alert": False}],
                  "notes": [...]},
  },
  "notes": ["…"],                         # 全局运行说明（可选）
}
```

## 版式口径

* 分节 `—— 一、结论 ——`；证券名/策略名按定宽左对齐（`%-16s` / `%-10s`）；
* 持仓行 `     %2d. %-10s %-10s %s  %6.1f%%`（名次两名右对齐，仓位右对齐 6 位）；
* **失败只给「本次没有可用信号 + 报错原文」，绝不编造持仓**；
* 两块对比的标题都带「执行日 + 信号日」，并注明是**目标持仓**（不含手数/金额）；
* 候选股两节（六、调仓日那期 / 七、今日模型）**不列任何个股行**（2026-11-13 用户口径：
  「不要列出板块的 300 多个成分股，改成不列，不要摘要」）：只给池口径原文 +
  「当日成分 N 只 ｜ 明细见 result/candidates_<信号日>.json 与 HTML 报告」；缺失时只给一句
  原因，不编造只数；
* 节序（2026-11-13 拆分）：一 结论 / 二 调仓日持仓变化 / **三 今日模型预测结果**（今日重算的
  观察值）/ **四 今日模型 vs 最近调仓日持股**（换仓预告对比）/ 五 当前应持持仓 /
  六 调仓日候选股 / 七 今日模型候选股 / 八 口径 / 九 因子在线 IC；
* 在线 IC 放**最后一节**（用户口径），每个因子两到三行，告警因子排前面；
* 交付给调用方的就是 `(subject, body)`，发送仍走 `common.util.mail.send_mail`（纯文本）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from rendering.email.text import TextMail, pct, pad, score

#: 状态词表 → 人读标签（2026-11-13 起只有成功/失败；未知状态兜底为「未知」）
STATUS_LABELS = {"ok": "成功", "failed": "失败"}
#: 市场代码 → 人读标签（不在表里就原样显示，如空字符串）
MARKET_LABELS = {"cn": "A股", "hk": "港股", "us": "美股"}


# --------------------------------------------------------------------------- #
# 单条信号的派生文案
# --------------------------------------------------------------------------- #
def rebalance_text(is_rebalance: Optional[bool]) -> str:
    """「今日是否换仓」的人读说法。"""
    if is_rebalance is None:
        return "每日（无固定换仓日）"
    return "是（按下方目标持仓调仓）" if is_rebalance else "否（维持当前持仓）"


def rebalance_dates(rebalance: Optional[Dict[str, Any]]) -> str:
    """上一 / 下一换仓日（下一日可能是估算值，显式标注）。"""
    rb = rebalance or {}
    parts: List[str] = []
    if rb.get("prev_rebalance"):
        parts.append(f"上一换仓日 {rb['prev_rebalance']}")
    if rb.get("next_rebalance"):
        suffix = "（预计）" if rb.get("next_rebalance_estimated") else ""
        parts.append(f"下一换仓日 {rb['next_rebalance']}{suffix}")
    return " ｜ ".join(parts)


def _financing(sig: Dict[str, Any]) -> float:
    """融资比例（现金为负时的绝对值）；无杠杆返回 0.0。"""
    cw = sig.get("cash_weight")
    return max(0.0, -float(cw)) if cw is not None else 0.0


def _leverage(sig: Dict[str, Any]) -> float:
    return float(sig.get("stock_weight") or 0.0)


def _level_text(holding: Dict[str, Any]) -> str:
    lv = holding.get("level")
    return f"（第 {int(lv)} 档）" if lv else ""


def _f4(metric_value: Any) -> str:
    """IC 数值（4 位、带符号）。"""
    try:
        return f"{float(metric_value):+.4f}"
    except (TypeError, ValueError):
        return "—"


def _pp(delta: Any) -> str:
    """仓位差值（百分点）。"""
    try:
        return f"{float(delta) * 100:+.1f}pp"
    except (TypeError, ValueError):
        return "—"


def _snap_label(snap: Optional[Dict[str, Any]]) -> str:
    """快照的人读标签：`20261109（信号日 20261106）`。"""
    if not snap:
        return "—"
    return f"{snap.get('exec_day') or '—'}（信号日 {snap.get('asof') or '—'}）"


def _snap_phrase(snap: Optional[Dict[str, Any]]) -> str:
    """小节标题用的短语（不套括号，避免与标题括号嵌套）：`执行日 20261109 · 信号日 20261106`。"""
    if not snap:
        return "—"
    return "执行日 %s · 信号日 %s" % (snap.get("exec_day") or "—", snap.get("asof") or "—")


def _pool_text(pool: Any) -> str:
    """池口径原文（`小市值低流动指数（主板∪创业板 · 流通市值<25亿 · …）`）。

    池定义固定写在 `predict.yaml` 的 `stock_candidates` 里，每日只按门槛重算**成分**；
    这里原样展示，不做「扩到全市场」的任何加工（2026-11-13 用户口径）。
    """
    return str(pool or "").strip() or "当日池"


# --------------------------------------------------------------------------- #
# 两块对比
# --------------------------------------------------------------------------- #
def _diff_head(mail_obj: TextMail, diff_dict: Dict[str, Any], *, left: str, right: str) -> bool:
    """写两块对比的标题行；返回 False = 无可比数据（原因由调用方统一从 `notes` 打）。"""
    if not diff_dict or not diff_dict.get("ok"):
        return False
    b, o = diff_dict.get("base") or {}, diff_dict.get("other") or {}
    sw = diff_dict.get("stock_weight") or {}
    mail_obj.line(f"   {left} {_snap_label(b)} → {right} {_snap_label(o)}")
    mail_obj.line("   持仓 %d 只 → %d 只（新增 %d / 剔除 %d）｜ 股票仓位 %s → %s（%s）"
           % (int(b.get("n") or 0), int(o.get("n") or 0),
              int(diff_dict.get("n_added") or 0), int(diff_dict.get("n_removed") or 0),
              pct(sw.get("base"), 0), pct(sw.get("other"), 0), _pp(sw.get("delta"))))
    return True


def _diff_rows(mail_obj: TextMail, diff_dict: Dict[str, Any]) -> None:
    """新增 / 剔除 / 保留逐只一行（保留行带名次与仓位变化）。"""
    for h in diff_dict.get("added") or []:
        mail_obj.line("     + 新增 %s %s %6.1f%%  第 %d 名"
               % (pad(h.get("code"), 10), pad((h.get("name") or "")[:10], 10),
                  100.0 * float(h.get("position") or 0.0), int(h.get("rank") or 0)))
    for h in diff_dict.get("removed") or []:
        mail_obj.line("     - 剔除 %s %s %6.1f%%  上期第 %d 名"
               % (pad(h.get("code"), 10), pad((h.get("name") or "")[:10], 10),
                  100.0 * float(h.get("position") or 0.0), int(h.get("rank") or 0)))
    for h in diff_dict.get("kept") or []:
        mail_obj.line("     ~ 保留 %s %s  名次 %d→%d ｜ 仓位 %s→%s"
               % (pad(h.get("code"), 10), pad((h.get("name") or "")[:10], 10),
                  int(h.get("prev_rank") or 0), int(h.get("rank") or 0),
                  pct(h.get("prev_position"), 1), pct(h.get("position"), 1)))
    if not (diff_dict.get("added") or diff_dict.get("removed") or diff_dict.get("kept")):
        mail_obj.line("     （持仓完全一致）")


def _rebalance_change_section(mail_obj: TextMail, sig: Dict[str, Any]) -> None:
    mail_obj.section("二、调仓日持仓变化")
    diff_dict = sig.get("rebalance_change") or {}
    ok = _diff_head(mail_obj, diff_dict, left="上一调仓日", right="最近调仓日")
    if ok:
        _diff_rows(mail_obj, diff_dict)
    for n in diff_dict.get("notes") or ([] if ok else ["暂无可比数据"]):
        mail_obj.line(f"   · {n}")
    mail_obj.line("   （对比的是**目标持仓**，不含账户手数/金额）")
    mail_obj.blank()


def _today_model_section(mail_obj: TextMail, sig: Dict[str, Any]) -> None:
    """**三、今日模型预测结果**（模型按信号日收盘重算的目标组合，观察值）。

    2026-11-13 用户口径：原来「今日模型 top N vs 最近调仓日持股」一节混装两件事
    （今天算了什么 / 与已执行的差多少），现在拆开——本节只讲「今天算出来的结果」，
    对比放下面的「四、今日模型 vs 最近调仓日持股」。
    """
    mail_obj.section("三、今日模型预测结果")
    holdings = sig.get("holdings") or []
    mail_obj.line("   信号日 %s ｜ 目标持仓 %d 只 ｜ 股票仓位 %s / 现金 %s"
           % (sig.get("asof") or "—", len(holdings),
              pct(sig.get("stock_weight"), 0), pct(sig.get("cash_weight"), 0)))
    if not holdings:
        mail_obj.line("   空仓")
        mail_obj.blank()
        return
    for h in holdings:
        mail_obj.line("     %2d. %s %s %s  %6.1f%%%s"
               % (int(h.get("rank") or 0), pad(h.get("code"), 10),
                  pad((h.get("name") or "")[:10], 10), score(h.get("score")),
                  100.0 * float(h.get("position") or 0.0), _level_text(h)))
    mail_obj.line("   （这是模型按信号日收盘数据重算的**观察值**，不是账户里已执行的持仓；"
           "下次调仓才按它执行）")
    mail_obj.blank()


def _drift_section(mail_obj: TextMail, sig: Dict[str, Any]) -> None:
    mail_obj.section("四、今日模型 vs 最近调仓日持股")
    diff_dict = sig.get("drift") or {}
    if diff_dict.get("ok"):
        b, o = diff_dict.get("base") or {}, diff_dict.get("other") or {}
        mail_obj.line("   基准 %s ｜ 今日模型 %s"
               % (_snap_label(b), o.get("asof") or "—"))
        mail_obj.line("   若今天调仓，将换掉 %d 只（新增 %d / 剔除 %d ｜ 持仓 %d → %d 只）"
               % (max(int(diff_dict.get("n_added") or 0), int(diff_dict.get("n_removed") or 0)),
                  int(diff_dict.get("n_added") or 0), int(diff_dict.get("n_removed") or 0),
                  int(b.get("n") or 0), int(o.get("n") or 0)))
        _diff_rows(mail_obj, diff_dict)
        mail_obj.line("   （今日一列是模型重算的观察值，不是实际持仓；下次调仓才按它执行）")
    for n in diff_dict.get("notes") or ([] if diff_dict.get("ok") else ["暂无可比数据"]):
        mail_obj.line(f"   · {n}")
    mail_obj.blank()


# --------------------------------------------------------------------------- #
# 候选股（2026-11-13 用户口径：模型到底从哪些票里选）
# --------------------------------------------------------------------------- #
def _candidates_section(mail_obj: TextMail, title: str, cand: Dict[str, Any], *,
                        held_codes: set = frozenset()) -> None:
    """候选股小节：**只给池口径与成分只数，不列任何个股行**（2026-11-13 用户口径）。

    用户原话：「邮件不要列出板块的 300 多个成分股，改成不列，不要摘要」——因此这里不做
    前 N 名缩略、也不标 `★`，只保留两行：池口径原文 + 「当日成分 N 只 ｜ 明细见 …」。
    明细在两个地方：`predict/<策略>/result/candidates_<信号日>.json`（机读）与同名 HTML 报告
    （折叠全量表，人读）。原因：池内成员 300+ 只，逐行列出会让邮件长达数百行。
    """
    mail_obj.section(title)
    if not cand.get("ok"):
        for n in cand.get("notes") or ["暂无可展示的候选股"]:
            mail_obj.line(f"   · {n}")
        mail_obj.blank()
        return
    n = int(cand.get("n") or len(cand.get("rows") or []))
    mail_obj.line("   候选池：%s" % _pool_text(cand.get("pool")))
    mail_obj.line("   当日成分 %d 只 ｜ 不逐一列出（池内成分太多，会让邮件过长）；"
           "明细见 predict/<策略>/result/candidates_%s.json 与同名 HTML 报告"
           % (n, cand.get("asof") or "<信号日>"))
    mail_obj.blank()


# --------------------------------------------------------------------------- #
# 在线 IC（最后一节）
# --------------------------------------------------------------------------- #
def _live_ic_section(mail_obj: TextMail, sig: Dict[str, Any]) -> None:
    mail_obj.section("九、因子在线 IC")
    ic = sig.get("live_ic") or {}
    if not ic.get("ok"):
        for n in ic.get("notes") or ["没有可展示的在线 IC 数据"]:
            mail_obj.line(f"   · {n}")
        mail_obj.blank()
        return
    windows = ic.get("windows") or []
    pct_th = ic.get("pct_threshold")
    criteria = "滚动均值历史分位 < %s 或连续负 >= %s 期" % (
        pct(pct_th, 0) if pct_th is not None else "—", ic.get("neg_streak"))
    mail_obj.line("   截止 %s ｜ forward %s 个交易日 ｜ 截面 Rank IC ｜ 告警 %d/%d 个因子"
           % (ic.get("through") or "—", ic.get("forward_days") or "—",
              int(ic.get("n_alert") or 0), int(ic.get("n_factors") or 0)))
    mail_obj.blank()
    for row_item in ic.get("rows") or []:
        flag = "⚠ 告警" if row_item.get("alert") else "  正常"
        mail_obj.line("   · %s ［%s］" % (row_item.get("factor_id") or "—", flag))
        parts = ["最新 %s" % _f4(row_item.get("ic_last"))]
        for w in windows:
            parts.append("%s 日均 %s（分位 %s）"
                         % (w, _f4(row_item.get("ic_roll%s" % w)), pct(row_item.get("pct%s" % w), 1)))
        mail_obj.line("     " + " ｜ ".join(parts))
        mail_obj.line("     连续负 %s 期 ｜ 有效样本 %s 期 ｜ 最近 3 期：%s"
               % (row_item.get("neg_streak"), row_item.get("n"), row_item.get("last3") or "—"))
    mail_obj.blank()
    mail_obj.line(f"   判据：{criteria}（阈值真身 config/equity_selection/multifactor/live_ic.yaml）")
    mail_obj.line("   口径：与调仓期限对齐的 forward 收益算截面 Rank IC（周频 = 5 个交易日），"
           "与四步筛选的固定 1 日 IC 不同源")
    mail_obj.blank()


# --------------------------------------------------------------------------- #
# 正文
# --------------------------------------------------------------------------- #
def render_text(payload: Dict[str, Any]) -> Tuple[str, str]:
    """payload → `(subject, body)`（单策略纯文本）。"""
    run_date = str(payload.get("run_date") or "")
    params_source = str(payload.get("params_source") or "")
    sig = dict(payload.get("signal") or {})
    notes: List[str] = list(payload.get("notes") or [])

    strategy = str(sig.get("strategy") or "—")
    status = str(sig.get("status") or "ok")
    label = STATUS_LABELS.get(status, "未知")
    subject = f"[量化上线] {strategy} 每日收盘信号 {run_date}（{label}）"

    market = sig.get("market")
    mail_obj = TextMail()
    mail_obj.line(f"【每日收盘信号】{strategy}").blank()
    mail_obj.line(f"运行日：{run_date} ｜ 市场：{MARKET_LABELS.get(market, market or '—')}"
           f" ｜ 状态：{label}")
    mail_obj.line(f"参数真身：{params_source}").blank()

    # ---- 失败：只给原因，不编造持仓 ----
    if status == "failed":
        kind = str(sig.get("failure_kind") or "")
        prev = dict(sig.get("prev_advice") or {})
        mail_obj.line(f"信号日：{sig.get('asof') or '—'} ｜ 本次没有可用信号").blank()
        mail_obj.section("一、失败原因")
        for ln in str(sig.get("error") or "（无错误信息）").splitlines():
            mail_obj.line(f"   {ln}")
        for n in sig.get("notes") or []:
            mail_obj.line(f"   · {n}")
        mail_obj.blank()
        mail_obj.section("二、现在该怎么做")
        if kind == "no_signal":
            # 这条不是故障：数据没推进 / 明显落后 / 当日候选为空 → 今天本就没有新信号
            mail_obj.line("   · 这是今天本来就不该有新信号（不是程序故障）："
                   "上期建议继续有效，不要重复下单。")
            if prev.get("asof"):
                tail = f"，发送时间 {prev['sent_at']}" if prev.get("sent_at") else ""
                mail_obj.line(f"   · 上期建议信号日 {prev['asof']}{tail}；本次失败没有覆盖它。")
            mail_obj.line("   · 等行情/数据更新后重跑：python predict.py")
        else:
            mail_obj.line("   · 这是异常（不是正常的「今天无信号」）："
                   "本次没有任何策略信号，不要据此下单。")
            mail_obj.line("   · 按上面「失败原因」里的修复命令处理后重跑：python predict.py")
        mail_obj.blank()
        mail_obj.section("三、口径")
        mail_obj.line("· 失败邮件不编造持仓与仓位；失败也不覆盖上一期建议文件。")
        mail_obj.line("· 每次运行只发一封（成功或失败），没有「补充信号」；修好后重跑会覆盖当天正文。")
        mail_obj.blank()
        mail_obj.line("（本邮件由根 predict.py 自动生成）")
        return subject, mail_obj.render()

    # ---- 成功：单策略日报 ----
    line = (f"信号日 {sig.get('asof')} ｜ 今日是否换仓 {rebalance_text(sig.get('is_rebalance'))}"
            f" ｜ 股票仓位 {pct(sig.get('stock_weight'), 0)}"
            f" ｜ 现金 {pct(sig.get('cash_weight'), 0)}")
    if _financing(sig) > 0:
        line += f"（融资 {_financing(sig):.0%}，杠杆 {_leverage(sig):.2f}x）"
    mail_obj.line(line)
    dates = rebalance_dates(sig.get("rebalance"))
    if dates:
        mail_obj.line(f"{dates}")
    mail_obj.blank()

    target = (sig.get("rebalance_change") or {}).get("target") or {}
    target_holdings = target.get("holdings") or []
    holdings = sig.get("holdings") or []
    n_target = len(target_holdings) if target_holdings else len(holdings)

    mail_obj.section("一、结论")
    mail_obj.line(f"今日换仓：{rebalance_text(sig.get('is_rebalance'))} ｜ 目标持仓 {n_target} 只")
    if target_holdings:
        mail_obj.line(f"   当前应持：最近调仓日 {_snap_label(target)} 的目标持仓")
    mail_obj.blank()

    _rebalance_change_section(mail_obj, sig)
    _today_model_section(mail_obj, sig)
    _drift_section(mail_obj, sig)

    # ---- 五、当前应持持仓（最近调仓日的目标持仓；无归档时退化为今日 top N） ----
    mail_obj.section("五、当前应持持仓")
    if target_holdings:
        mail_obj.line(f"   来源：最近调仓日 {_snap_label(target)} 的归档（**目标持仓**，按它执行）")
        for h in target_holdings:
            mail_obj.line("     %2d. %s %s %s  %6.1f%%"
                   % (int(h.get("rank") or 0), pad(h.get("code"), 10),
                      pad((h.get("name") or "")[:10], 10), score(h.get("score")),
                      100.0 * float(h.get("position") or 0.0)))
    elif holdings:
        mail_obj.line("   ⚠ 没有最近调仓日的归档，下面是**今日模型重算的 top N**（观察值，不是已执行持仓）")
        for h in holdings:
            mail_obj.line("     %2d. %s %s %s  %6.1f%%%s"
                   % (int(h.get("rank") or 0), pad(h.get("code"), 10),
                      pad((h.get("name") or "")[:10], 10), score(h.get("score")),
                      100.0 * float(h.get("position") or 0.0), _level_text(h)))
    else:
        mail_obj.line("   空仓")
    mail_obj.blank()

    # ---- 六、七、候选股（2026-11-13 用户口径：只报只数，不列个股） ----
    rc = sig.get("rebalance_change") or {}
    target_snap = rc.get("target") or {}
    _candidates_section(
        mail_obj, "六、调仓日候选股（%s）" % _snap_phrase(target_snap),
        rc.get("candidates") or {})
    _candidates_section(
        mail_obj, "七、今日模型候选股（信号日 %s）" % (sig.get("asof") or "—"),
        sig.get("candidates") or {})

    # ---- 八、口径 ----
    mail_obj.section("八、口径")
    mail_obj.line("· 个股仓位 = 占总资产比例；股票总仓位 = 个股仓位之和；现金仓位 = 1 − 股票总仓位。")
    mail_obj.line("· 三者恒等：Σ 个股 + 现金 = 100%；现金为负 = 融资买入"
           "（如股票 150% / 现金 −50% = 1.5x 杠杆）。")
    mail_obj.line("· 收盘出信号、下一交易日开盘成交；参考价 = 信号日收盘价。")
    mail_obj.line("· 「调仓日持仓变化」按**执行日前一交易日（信号日）**归档对比：周频执行日是周一开盘，"
           "实际持有的是上周五收盘算出的那套。")
    mail_obj.line("· 本邮件只给目标持仓与仓位，不含账户信息（手数/金额/买卖差额请自行对照券商）。")
    mail_obj.blank()

    # ---- 六、因子在线 IC（用户要求：放最后） ----
    _live_ic_section(mail_obj, sig)

    if notes:
        mail_obj.line("—— 运行说明 ——")
        for n in notes:
            mail_obj.line(f"· {n}")
        mail_obj.blank()

    mail_obj.line("（本邮件由根 predict.py 自动生成）")
    return subject, mail_obj.render()


__all__ = ["STATUS_LABELS", "MARKET_LABELS", "rebalance_text", "rebalance_dates", "render_text"]
