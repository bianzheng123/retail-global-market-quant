# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.signals：财报后「站上均线」突破 + 跌破均线止损的信号层。

**市场无关的纯函数层**：只吃 `{field: DataFrame}` 宽表 + 事件表，不出现任何市场判断
（市场差异全部在 `data.load_market()` 装配层）。

**口径（写死，改这里才算改策略）**：

| 环节 | 口径 |
|---|---|
| 观察起点 | `pub_g == "before"`（盘前公布）→ 财报日当天（须为交易日且有 bar）；`after` / `unknown` → 财报日**次一交易日** |
| 突破 | 观察窗口（`observe_window` 个交易日，含起点）内**首个** `close > MA(ma_window)`（复权价，MA 含当日） |
| 买入 | 突破日**次日开盘**（与 A 股回测引擎同一成交口径） |
| 止损（三种口径，**统一在本层判定**，同一「收盘判定 → 次日开盘卖」执行口径） | `ma_break`：`close < MA×(1-pct)`；`fixed_pct`：`close <= 入场价×(1-fixed_pct)`；`ma_break_or_fixed`：两者**取先触发**（= 给止损距离封顶，等价于「止损距离上限」）；`none`：不止损。触发源分别记为 `stop` / `stop_fixed` |
| 仓位 | 最多 `n_holdings` 只，每只目标权重 `1/n_holdings`，**不足则留现金**（`fill_to_full=False`） |
| 并发 | 冲突时按「`earn_date` 升序、同日按 ticker」先到先得；持仓期内同票新信号忽略 |
| 重复入场 | 平仓后可因**新一次**财报再次入场（不受上一次影响） |

输出的是 `validation.backtest.engine.Backtester` 需要的 `targets{执行日: {code: 权重}}`：
**只在持仓集合发生变化的日子发 target**（每天重发会把权重天天拉回 1/N，等于每日再平衡，
白交换手成本）——这是本模块最容易写错的一处，勿改成逐日全量 target。
"""
import numpy as np
import pandas as pd
from typing import Any, Dict, Mapping, Optional, Sequence

# 内部参数字典（**不是**配置真身）。数值字段（ma_window / observe_window / n_holdings /
# stop_loss_pct / stop_fixed_pct）**没有本模块缺省**：唯一真身是实验 `train.yaml` 的
# `strategy_equity_selection.para.confirm.*` / `strategy_equity_selection.n_holdings` /
# `strategy_equity_selection.stop_loss.*`，由 `from_spec()` 必传（缺键在 `resolve_params()`
# 报错并指出该写哪个字段）。2026-11-13 起 `config/equity_selection/earnings_event/signals.yaml`
# 已删除，本模块不再读任何 config 文件。
#: 只保留**枚举/词表类**缺省（它们不是阈值，是分派用的「词汇」）
DEFAULTS = {
    "rule": "close_above_ma",   # close_above_ma / cross_above_ma = stock_selection.confirm.rule
    "stop_mode": "ma_break",    # ma_break / fixed_pct / ma_break_or_fixed / none
}

#: 必填数值字段 → 实验 `train.yaml` 里的字段路径（报错文案用，口径见模块 docstring）
_REQUIRED_FIELDS = (
    ("ma_window", "strategy_equity_selection.para.confirm.ma_window"),
    ("observe_window", "strategy_equity_selection.para.confirm.observe_window"),
    ("n_holdings", "strategy_equity_selection.n_holdings"),
)

STOP_MODES = ("ma_break", "fixed_pct", "ma_break_or_fixed", "none")
CONFIRM_RULES = ("close_above_ma", "cross_above_ma", "golden_cross", "gap_golden_cross")


def from_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """配置（五块）→ 本模块内部参数。**唯一**的 spec→signal 映射点，别的模块别自己拼。

    选股口径（2026-11-11 起）读 `strategy_equity_selection.para.confirm`（原顶层 `screen.confirm`）。
    """
    ssel = spec["strategy_equity_selection"]["para"]
    cf = ssel.get("confirm") or {}
    st = spec["strategy_equity_selection"]
    sl = st.get("stop_loss") or {}
    enabled = bool(sl.get("enabled"))
    return resolve_params({
        "ma_window": cf.get("ma_window"),
        "observe_window": cf.get("observe_window"),
        "rule": cf.get("rule"),
        "n_holdings": st.get("n_holdings"),
        "pyramid": dict(ssel.get("pyramid") or {}),
        "vol_target": float(ssel.get("vol_target") or 0),
        "stop_mode": str(sl.get("mode") or "ma_break") if enabled else "none",
        "stop_loss_pct": float(sl.get("pct")) if (enabled and sl.get("pct") is not None) else None,
        "stop_fixed_pct": float(sl.get("fixed_pct")) if enabled and sl.get("fixed_pct") else None,
    })


def resolve_params(config_dict: Mapping[str, Any] | None = None
                   ) -> Dict[str, Any]:
    """把参数字典合并到 DEFAULTS 上并做类型/取值校验。

    数值字段**没有缺省**（2026-11-13 起）：缺失即 `SystemExit` 并列出该写实验 `train.yaml` 的哪一行。
    """
    params_dict = dict(DEFAULTS)
    for param_name, value in (config_dict or {}).items():
        if value is not None:
            params_dict[param_name] = value
    missing = [f"  {param_name} ← {where}" for param_name, where in _REQUIRED_FIELDS if params_dict.get(param_name) is None]
    if missing:
        raise SystemExit("[et-signal] 缺少必填参数（真身 = 实验 train.yaml，本模块不再给缺省）：\n"
                         + "\n".join(missing))
    params_dict["ma_window"] = int(params_dict["ma_window"])
    params_dict["observe_window"] = int(params_dict["observe_window"])
    params_dict["n_holdings"] = int(params_dict["n_holdings"])
    params_dict["rule"] = str(params_dict["rule"] or "close_above_ma")
    params_dict["stop_mode"] = str(params_dict["stop_mode"] or "none")
    if params_dict["rule"] not in CONFIRM_RULES:
        raise ValueError(f"[et-signal] rule={params_dict['rule']!r} 不合法（可选 {list(CONFIRM_RULES)}）")
    if params_dict["stop_mode"] not in STOP_MODES:
        raise ValueError(f"[et-signal] stop_mode={params_dict['stop_mode']!r} 不合法（可选 {list(STOP_MODES)}）")
    need_ma = params_dict["stop_mode"] in ("ma_break", "ma_break_or_fixed")
    need_fixed = params_dict["stop_mode"] in ("fixed_pct", "ma_break_or_fixed")
    if params_dict["stop_mode"] == "none":
        params_dict["stop_loss_pct"] = params_dict["stop_fixed_pct"] = None
    if need_ma:
        if params_dict["stop_loss_pct"] is None:
            raise ValueError("[et-signal] stop_mode 需要 strategy.stop_loss.pct（均线止损幅度）")
        params_dict["stop_loss_pct"] = float(params_dict["stop_loss_pct"])
        if not (0.0 <= params_dict["stop_loss_pct"] < 1.0):
            raise ValueError("[et-signal] strategy.stop_loss.pct 必须在 [0,1)"
                             f"（0 = 跌破均线本身就走）: {params_dict['stop_loss_pct']}")
    else:
        params_dict["stop_loss_pct"] = None
    if need_fixed:
        if params_dict["stop_fixed_pct"] is None:
            raise ValueError("[et-signal] stop_mode 需要 strategy.stop_loss.fixed_pct（成本止损幅度，"
                             "如 0.10 = 亏 10% 就走）")
        params_dict["stop_fixed_pct"] = float(params_dict["stop_fixed_pct"])
        if not (0.0 < params_dict["stop_fixed_pct"] < 1.0):
            raise ValueError(f"[et-signal] strategy.stop_loss.fixed_pct 必须在 (0,1): {params_dict['stop_fixed_pct']}")
    else:
        params_dict["stop_fixed_pct"] = None
    if params_dict["ma_window"] < 2 or params_dict["observe_window"] < 1 or params_dict["n_holdings"] < 1:
        raise ValueError(f"[et-signal] 参数非法: {params_dict}")
    return params_dict


def moving_average(close_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """简单移动平均。

    `min_periods` 取 `max(2, int(window*0.8))` 而不是严格等于 window：
    个股只要**缺一天**收盘价，严格口径会让其后 **window 个交易日**的均线全变 NaN
    （REGN 2015-06-09 缺 1 天 → MA50 断到 2015-08-18，图上均线只画出一半，且那 50 天无法入场）。
    放宽后最多容忍 20% 的缺口，均线连续。
    """
    w = int(window)
    mp = max(2, int(w * 0.8))
    return close_df.astype("float64").rolling(window=w, min_periods=mp).mean()


# --------------------------------------------------------------------------- #
# 一、事件 → 突破日（事件级，与持仓/并发无关）
# --------------------------------------------------------------------------- #
def find_breakouts(events: pd.DataFrame, close_df: pd.DataFrame,
                   ma_df: pd.DataFrame, trade_days: Sequence[str],
                   params: Mapping[str, Any], high_df: Any = None,
                   fill_at: str = "next_open", above_df: Any = None,
                   fast_df: Any = None, open_df: Any = None,
                   vol_df: Any = None,
                   vol_ratio_min: float = 0.0) -> pd.DataFrame:
    """每个财报事件在观察窗口内找**首个**突破日。

    返回 DataFrame，一行一个事件：
    `ts_code / earn_date / pub_g / period_text / obs_start / breakout_date /
     days_to_breakout / status`；
    `status ∈ {breakout, no_breakout, no_ma, no_window}`（后三者都在漏斗里计数）。
    """
    window = int(params["observe_window"])
    day_pos = {trade_date: day_index for day_index, trade_date in enumerate(trade_days)}
    codes = list(close_df.columns)
    col = {stock_code: j for j, stock_code in enumerate(codes)}
    close_np = close_df.to_numpy(dtype="float64")
    ma_np = ma_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
    n_days = len(trade_days)

    def _obs_start(earn_date: str, pub_g: str) -> Optional[int]:
        """观察起点下标；返回 None = 该事件没有可观察的交易日。"""
        day_index = day_pos.get(earn_date)
        if pub_g == "before" and day_index is not None:
            return day_index
        if day_index is not None:
            return day_index + 1 if day_index + 1 < n_days else None
        # 财报日不是交易日（美股节假日等）→ 取严格晚于它的第一个交易日
        insert_pos = int(np.searchsorted(np.array(trade_days), earn_date, side="left"))
        return insert_pos if insert_pos < n_days else None

    # 向量化预计算：`above[i, j]` = 该股当日「入场条件成立」
    # · 传了 `above_df`（signal_mode=trend，由 trend.trend_above 预算）→ 直接用它：
    #   趋势确认（ADX 强度 + MA20 斜率方向）与均线穿越是两套判定，不能混
    has_ma = np.isfinite(ma_np)
    _rule = str(params.get("rule") or "close_above_ma")
    if above_df is not None:
        above = (above_df.reindex(index=trade_days, columns=codes)
                 .fillna(False).to_numpy(dtype=bool))
    else:
        above = np.isfinite(close_np) & np.isfinite(ma_np) & (close_np > ma_np)
    if above_df is not None:
        pass                      # 趋势模式：不做穿越/盘中二次加工
    elif _rule == "gap_golden_cross":
        # 财报后「跳空高开」且「双均线已是多头（金叉已成立）」→ 开盘即可买
        # 跳空 = 今日开盘 > 昨日最高（真缺口，不是普通高开）
        if fast_df is None or open_df is None or high_df is None:
            raise SystemExit("[et-signal] rule=gap_golden_cross 需要 fast_df + open_df + high_df")
        fast_np = fast_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
        open_np = open_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
        high_np = high_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
        okf = np.isfinite(fast_np) & np.isfinite(ma_np)
        bull = okf & (fast_np > ma_np)                     # 金叉成立（多头排列）
        gap = np.zeros_like(bull)
        gap[1:] = (np.isfinite(open_np[1:]) & np.isfinite(high_np[:-1])
                   & (open_np[1:] > high_np[:-1]))
        above = bull & gap
    elif _rule == "golden_cross":
        # 金叉：快线今日在慢线上方、昨日不在（由下向上穿）—— 震荡里只被「真交叉」触发
        if fast_df is None:
            raise SystemExit("[et-signal] rule=golden_cross 需要 fast_df（快线均线）")
        fast_np = fast_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
        okf = np.isfinite(fast_np) & np.isfinite(ma_np)
        now_up = okf & (fast_np > ma_np)
        prev_dn = np.zeros_like(now_up)
        prev_dn[1:] = okf[:-1] & (fast_np[:-1] <= ma_np[:-1])
        above = now_up & prev_dn
    elif _rule == "cross_above_ma":
        # 只认「上穿」：昨日收盘不在均线上方、今日站上 → 财报前就在均线上方的票不算突破
        prev_above = np.zeros_like(above)
        prev_above[1:] = above[:-1]
        above = above & ~prev_above
    # 盘中触发（仅均线类 rule）：当日最高价触及均线，且**昨日收盘在均线下方**（真上穿）
    # ⚠️ 必须放在 rule 分支之后 —— 否则会盖掉 golden_cross / gap_golden_cross 的判定
    if _rule in ("close_above_ma", "cross_above_ma") and str(fill_at) == "intraday":
        if high_df is None:
            raise SystemExit("[et-signal] fill_at=intraday 需要 high_df（盘中触发判定）")
        _high_np = high_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
        _touch = np.isfinite(_high_np) & np.isfinite(ma_np) & (_high_np >= ma_np)
        _prev_below = np.zeros_like(_touch)
        _prev_below[1:] = (np.isfinite(close_np[:-1]) & np.isfinite(ma_np[:-1])
                           & (close_np[:-1] < ma_np[:-1]))
        above = _touch & _prev_below

    # 换手率代理（美股无 turnover_rate）：成交量 / 20 日均量；
    # 放量才允许开仓（「Volume on the gap」——财报后无量突破多为假突破）
    if vol_df is not None and float(vol_ratio_min or 0) > 0:
        _v = vol_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
        _base = (pd.DataFrame(_v)
                 .rolling(20, min_periods=10).mean().to_numpy(dtype="float64"))
        with np.errstate(invalid="ignore", divide="ignore"):
            _ratio = np.where(_base > 0, _v / _base, np.nan)
        above = above & np.isfinite(_ratio) & (_ratio >= float(vol_ratio_min))

    rows = []
    for event_row in events.itertuples(index=False):
        code = getattr(event_row, "ts_code")
        earn_date = getattr(event_row, "earn_date")
        pub_g = getattr(event_row, "pub_g")
        j = col.get(code)
        rec = {
            "ts_code": code,
            "name": getattr(event_row, "name", None),
            "earn_date": earn_date,
            "pub_g": pub_g,
            "period_text": getattr(event_row, "period_text", None),
            "obs_start": None,
            "breakout_date": None,
            "days_to_breakout": None,
            "status": "no_window",
        }
        if j is None:
            rec["status"] = "no_data"
            rows.append(rec)
            continue
        i0 = _obs_start(earn_date, pub_g)
        if i0 is None:
            rows.append(rec)
            continue
        rec["obs_start"] = trade_days[i0]
        i_end = min(i0 + window, n_days)
        seg = above[i0:i_end, j]
        if seg.any():
            breakout_offset = int(seg.argmax())
            rec["breakout_date"] = trade_days[i0 + breakout_offset]
            rec["days_to_breakout"] = breakout_offset
            rec["status"] = "breakout"
        else:
            rec["status"] = "no_breakout" if has_ma[i0:i_end, j].any() else "no_ma"
        rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out):
        hit_count = out["status"].value_counts().to_dict()
        print(f"[et-signal] 事件突破扫描：{len(out)} 个事件，{hit_count}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# 二、突破事件 → 每日目标权重（组合级：并发槽位 + 止损）
# --------------------------------------------------------------------------- #
def build_schedule(close_df: pd.DataFrame, ma_df: pd.DataFrame,
                   trade_days: Sequence[str], breakouts: pd.DataFrame,
                   params: Mapping[str, Any], start_c: Any = None,
                   open_df: Any = None, fill_at: str = "next_open",
                   low_df: Any = None, weak_df: Any = None,
                   stop_fill: str = "next_open", fast_df: Any = None,
                   rank_np: Any = None, rank_desc: bool = True,
                   t1: bool = False) -> Dict[str, Any]:
    """按交易日推进，模拟「突破入场 / 跌破 MA×（1-stop）离场 / 最多 N 只」的持仓集合。

    返回 dict：
      · `targets`    `{执行日: {code: 1/N}}`，**只在持仓集合变化的日子**给出（见模块 docstring）
      · `exit_hints` `{执行日: {code: "stop" | "stop_fixed"}}`，给 `trade_log` 标注止损来源
        （`stop`=均线止损、`stop_fixed`=成本止损；其余卖出记 target_out）
      · `entry_meta` `{(code, 入场日): {earn_date, pub_g, period_text}}`，供报告按盘前/盘后分组
      · `status`     `{(code, earn_date): entered|no_slot|already_held|no_price|no_next_day}`

    成交时刻 `fill_at`（与 `backtest.fill_at` 同源，必须一起改，否则会白晚一天）：
      · `next_open`（默认）：突破日 i 的信号在 `trade_days[i+1]` 执行，`entry_px = open[i+1]`
      · `same_close`       ：信号在 `trade_days[i]` **当日收盘**执行，`entry_px = close[i]`
      · `breakout_close`   ：**历史别名**，本模块按「当日收盘」处理（与 `same_close` 等价）。
        公共层 `breakout_close` 指「信号日 + 1 收盘」，但本策略跑在 `unit="event"`（不走日历），
        执行日由本函数的日程决定，所以两者在本模块不可区分。**新配置请写 `same_close`**。
      · `intraday`         ：信号日盘中触发价（需 `low_df`）

    `t1=True`（A 股 T+1 交易所规则，由装配层声明）：**当日开盘买入的票当日不允许卖出**，
    因此「盘中止损」在入场当日不生效（把入场日的盘中破线顺延到次日判定）。
    A 股 tushare 无盘前/盘中披露时间，事件锚点已按「次一交易日」保守起算，本参数只作用于
    止损腿，不改入场。美股（t1=False）无此约束，行为与改造前逐位一致。
    """
    n_slots = int(params["n_holdings"])
    w = 1.0 / n_slots
    mode = str(params.get("stop_mode") or "none")
    use_ma = mode in ("ma_break", "ma_break_or_fixed")
    use_fixed = mode in ("fixed_pct", "ma_break_or_fixed")
    stop = float(params["stop_loss_pct"]) if (use_ma and params.get("stop_loss_pct") is not None) else 0.0
    stop_fixed = (float(params["stop_fixed_pct"])
                  if (use_fixed and params.get("stop_fixed_pct") is not None) else 0.0)
    fill_at = str(fill_at or "next_open")
    if fill_at not in ("next_open", "same_close", "breakout_close", "intraday"):
        raise ValueError(f"[et-signal] fill_at={fill_at!r} 不合法（可选 "
                         f"('next_open', 'same_close', 'breakout_close', 'intraday')）")
    # 两种「收盘成交」档在本模块同义（都表示信号日当天收盘执行）：本策略跑在
    # `unit="event"`，执行日由本函数的日程决定、不走日历偏移，因此 `same_close`
    # 与历史别名 `breakout_close` 不可区分。新配置请写 `same_close`。
    fill_close = fill_at in ("same_close", "breakout_close")
    fill_intra = (fill_at == "intraday")
    # 止损成交口径与入场解耦：入场等收盘（趋势是日频状态），止损盘中触及即走
    stop_intra = (str(stop_fill) == "intraday") or fill_intra
    same_day = fill_close or fill_intra          # intraday 也是信号当日成交
    if fill_intra and low_df is None:
        raise SystemExit("[et-signal] fill_at=intraday 需要 low_df（盘中破线判定）")
    if fill_intra and open_df is None:
        raise SystemExit("[et-signal] fill_at=intraday 需要 open_df（成交价 = max/min(开盘, 线)）")
    if use_fixed and open_df is None and not fill_close and not fill_intra:
        raise SystemExit("[et-signal] stop_mode 含成本止损，必须传 open_df（入场成交价基准）；"
                         "不允许静默退化为纯均线止损")
    codes = list(close_df.columns)
    col = {stock_code: j for j, stock_code in enumerate(codes)}
    # 与 ma/open/low 同口径：先按 `trade_days` 对齐再取矩阵。
    # 不对齐会让「某字段多一天」把 close 矩阵拉短（美股按分片并集建轴时实测 5069 vs 5068），
    # 随后 `close_np[day_index, j]` 直接 IndexError。
    close_np = close_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
    ma_np = ma_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
    open_np = (open_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
               if open_df is not None else None)
    low_np = (low_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
              if low_df is not None else None)
    # signal_mode=trend：离场判定用「趋势转弱」布尔宽表（由 trend.trend_weak 预算）
    weak_np = (weak_df.reindex(index=trade_days, columns=codes)
               .fillna(False).to_numpy(dtype=bool) if weak_df is not None else None)
    # 双均线：死叉当日（快线由上方转下方）→ 离场
    dead_np = None
    if fast_df is not None:
        fast_np = fast_df.reindex(index=trade_days, columns=codes).to_numpy(dtype="float64")
        okf = np.isfinite(fast_np) & np.isfinite(ma_np)
        now_dn = okf & (fast_np < ma_np)
        prev_up = np.zeros_like(now_dn)
        prev_up[1:] = okf[:-1] & (fast_np[:-1] >= ma_np[:-1])
        dead_np = now_dn & prev_up
    n_days = len(trade_days)

    valid_days = set(trade_days)
    by_day = {}
    for breakout_row in breakouts.itertuples(index=False):
        trade_date = getattr(breakout_row, "breakout_date")
        if not isinstance(trade_date, str) or trade_date not in valid_days:
            continue                      # 无突破（None/NaN）或不在交易日网格上
        by_day.setdefault(trade_date, []).append(
            (str(getattr(breakout_row, "earn_date")), str(getattr(breakout_row, "ts_code")),
             str(getattr(breakout_row, "pub_g")), getattr(breakout_row, "period_text")))
    for trade_date in by_day:
        by_day[trade_date].sort()          # earn_date 升序、同日按 ticker 先到先得

    targets, exit_hints, entry_meta, status = {}, {}, {}, {}
    fill_px = {}                  # {日: {code: 实际成交价}}（intraday 用；买卖共用）
    # ---- 多级仓位（金字塔加仓）----
    # 初始只给 base_w，留出加仓空间；持仓满 step_days 的整数倍且**仍在均线上方**时升一档，
    # 加满后回到与不加仓相同的满仓权重（base_w × (1 + steps × step_weight) = w）
    _pyr = params.get("pyramid") or {}
    pyr_on = bool(_pyr.get("enabled"))
    pyr_steps = int(_pyr.get("steps", 2) or 2)
    pyr_days = max(1, int(_pyr.get("step_days", 10) or 10))
    # step_weight 支持标量（每档等幅）或列表（逐档不同，用于「递减加仓」金字塔）
    # 例：0.6 = 每档 +60%；[0.6, 0.3] = 第一档 +60%、第二档 +30%（越加越轻）
    _sw = _pyr.get("step_weight", 0.5)
    if isinstance(_sw, (list, tuple)):
        _weights = [float(weight_value) for weight_value in _sw]
    else:
        _weights = [float(_sw or 0.5)] * int(pyr_steps)
    pyr_add = _weights[0] if _weights else 0.5
    _cum = [0.0]
    for _w in _weights[:pyr_steps]:
        _cum.append(_cum[-1] + _w)      # _cum[k] = 前 k 档累计加仓比例
    pyr_max_gross = float(_pyr.get("max_gross") or 0)     # >0 时封顶总仓位（如 1.5 = 最多 150%）
    pyr_min_profit = float(_pyr.get("min_profit") or 0)   # 加仓要求浮盈 >= 该值（>0 才只给赢家加）
    pyr_keep_lv = bool(_pyr.get("keep_lv"))               # 换仓时保留加仓档位（默认 False = 重置）
    # 满仓起步：加仓部分用杠杆买（总仓位可 >100%，融资成本由 回测引擎逐日计提）
    base_w = w
    pyr_lv = {}
    entry_i = {}

    book = []                     # 保持顺序的持仓代码（先入在前）
    entry_px = {}                 # code -> 入场成交价（次日开盘），成本止损基准
    prev_set = set()

    for day_index, trade_date in enumerate(trade_days):
        if start_c and trade_date < start_c:
            continue
        # ---- 1) 收盘判定止损 → 次一交易日开盘卖（三种口径都在本层判，避免两层各判一次） ----
        #   ma_break      : close < MA×(1-pct)                → 记 stop
        #   fixed_pct     : close <= 入场价×(1-fixed_pct)      → 记 stop_fixed
        #   ma_break_or_fixed: 任一命中（取先触发）            → 按实际触发者记 stop / stop_fixed
        #   none          : 不止损
        exits = []
        if use_ma or use_fixed:
            for stock_code in book:
                j = col.get(stock_code)
                if j is None:
                    continue
                # T+1（A 股）：当日开盘买入的票当日不可卖 → 入场日的盘中止损顺延到次日判定
                if (t1 and stop_intra
                        and entry_i.get(stock_code) == (day_index if same_day else day_index - 1)):
                    continue
                cur_price = close_np[day_index, j]
                if not np.isfinite(cur_price):
                    continue
                mv = ma_np[day_index, j]
                ep = entry_px.get(stock_code)
                level_ma = (mv * (1.0 - stop)) if (use_ma and np.isfinite(mv)) else np.nan
                level_fx = ((ep * (1.0 - stop_fixed))
                            if (use_fixed and ep is not None and np.isfinite(ep)) else np.nan)
                # 死叉离场（日频状态，收盘判定 → 次日开盘；比「跌破均线」迟钝，震荡里少被打）
                if dead_np is not None and bool(dead_np[day_index, j]):
                    exits.append((stock_code, "stop"))
                    continue
                if weak_np is not None:
                    # 趋势模式：趋势转弱（ADX 跌破阈值 / 斜率转负）即离场；成本止损腿保留
                    hit_trend = bool(weak_np[day_index, j])
                    hit_fx = bool(np.isfinite(level_fx) and cur_price <= level_fx)
                    if hit_trend or hit_fx:
                        exits.append((stock_code, "stop" if hit_trend else "stop_fixed"))
                    continue
                if stop_intra:
                    # 盘中触发止损：最低价触及「更高的那条线」即成交，成交价 = min(开盘, 触发价)
                    cand = [(lv, nm) for lv, nm in ((level_ma, "stop"), (level_fx, "stop_fixed"))
                            if np.isfinite(lv)]
                    if not cand:
                        continue
                    level, trig = max(cand, key=lambda item: item[0])
                    lo_px = low_np[day_index, j]
                    if np.isfinite(lo_px) and lo_px <= level:
                        exits.append((stock_code, trig))
                        o_px = open_np[day_index, j] if open_np is not None else np.nan
                        px_sell = min(o_px, level) if np.isfinite(o_px) else level
                        fill_px.setdefault(trade_date, {})[stock_code] = float(px_sell)
                    continue
                hit_ma = bool(np.isfinite(level_ma) and cur_price < level_ma)
                hit_fx = bool(np.isfinite(level_fx) and cur_price <= level_fx)
                if hit_ma or hit_fx:
                    exits.append((stock_code, "stop" if hit_ma else "stop_fixed"))
        keep = [stock_code for stock_code in book if stock_code not in {stock_code for stock_code, _ in exits}]

        # ---- 2) 当日突破信号 → 补空槽（先到先得） ----
        entries = []
        cands = by_day.get(trade_date, [])
        if cands:
            n_free = n_slots - len(keep)
            held_now = set(keep)
            # 先收集全部合格候选（不扣槽位），再按 rank_np 排序取前 n_free 个；
            # rank_np=None 时保持原「先到先得」顺序，行为逐位不变。
            _pool = []
            for earn_date, code, pub_g, period in cands:
                key = (code, earn_date)
                if code in held_now or code in {e[0] for e in _pool}:
                    status[key] = "already_held"
                    continue
                j = col.get(code)
                if j is None or ((day_index >= n_days) if same_day else (day_index + 1 >= n_days)):
                    status[key] = "no_next_day"
                    continue
                if fill_intra:
                    o_px = open_np[day_index, j] if open_np is not None else np.nan
                    m_px = ma_np[day_index, j]
                    px_fill = (max(o_px, m_px) if (np.isfinite(o_px) and np.isfinite(m_px))
                               else np.nan)
                else:
                    px_fill = close_np[day_index, j] if fill_close else close_np[day_index + 1, j]
                if not np.isfinite(px_fill) or not np.isfinite(close_np[day_index, j]):
                    status[key] = "no_price"
                    continue
                _rv = (float(rank_np[day_index, j])
                       if (rank_np is not None and np.isfinite(rank_np[day_index, j])) else np.nan)
                _pool.append((code, earn_date, pub_g, period, _rv))

            # 排序：rank_desc=True 取大值优先，False 取小值优先；NaN 一律排最后
            if rank_np is not None and len(_pool) > 1:
                if rank_desc:
                    _pool.sort(key=lambda item: (-item[4] if np.isfinite(item[4]) else np.inf))
                else:
                    _pool.sort(key=lambda item: (item[4] if np.isfinite(item[4]) else np.inf))

            for code, earn_date, pub_g, period, _rv in _pool:
                key = (code, earn_date)
                if n_free <= 0:
                    status[key] = "no_slot"
                    continue
                entries.append((code, earn_date, pub_g, period))
                n_free -= 1
                status[key] = "entered"

        new_book = keep + [e[0] for e in entries]
        for _c in new_book:
            entry_i.setdefault(_c, day_index)
        for _c, _ in exits:
            pyr_lv.pop(_c, None)
            entry_i.pop(_c, None)
        new_set = set(new_book)

        # ---- 3) 发 target ----
        # stop_intra（盘中止损）：卖出发生在**当日收盘前**，所以卖出后的持仓要记在当日 targets，
        #   否则回测引擎要到次日才看到「该卖」，盘中触发就白算了；买入仍按 fill_at 记到次日。
        # 多级仓位：只在「无卖出、无新买」的日子升档，避免与调仓 targets 抢同一天
        # max_gross > 0 时封顶总仓位：候选权重和超限则本次不升档（硬性防杠杆失控）
        if pyr_on and keep and not exits and new_set == prev_set and day_index < n_days:
            _cur_g = sum(base_w * (1.0 + _cum[min(pyr_lv.get(stock_code, 0), len(_cum) - 1)])
                         for stock_code in keep)
            _cand = dict(pyr_lv)
            for stock_code in keep:
                j = col.get(stock_code)
                if j is None:
                    continue
                px_c, mv_c = close_np[day_index, j], ma_np[day_index, j]
                if not (np.isfinite(px_c) and np.isfinite(mv_c)) or px_c <= mv_c:
                    continue
                # 只给已经浮盈的仓位加杠杆：横盘不涨的票不加（否则只是把杠杆做大）
                if pyr_min_profit > 0:
                    _ep = entry_px.get(stock_code)
                    if _ep is None or not np.isfinite(_ep) or (px_c / _ep - 1.0) < pyr_min_profit:
                        continue
                pyramid_level = min((day_index - entry_i.get(stock_code, day_index)) // pyr_days, pyr_steps)
                if pyramid_level > _cand.get(stock_code, 0):
                    _cand[stock_code] = pyramid_level
            _tw = {stock_code: base_w * (1.0 + _cum[min(_cand.get(stock_code, 0), len(_cum) - 1)])
                   for stock_code in keep}
            _g = float(sum(_tw.values()))
            if _g > _cur_g + 1e-9 and (pyr_max_gross <= 0 or _g <= pyr_max_gross + 1e-9):
                pyr_lv.update(_cand)
                targets[trade_days[day_index]] = _tw

        if stop_intra and exits and (day_index < n_days):
            d0 = trade_days[day_index]
            targets[d0] = {stock_code: w for stock_code in keep}
            exit_hints.setdefault(d0, {}).update({stock_code: why for stock_code, why in exits})

        # 只在持仓集合变化的日子发 target（避免每日再平衡白交成本）
        if new_set != prev_set and ((day_index < n_days) if same_day else (day_index + 1 < n_days)):
            nxt = trade_days[day_index] if same_day else trade_days[day_index + 1]
            # 换仓日的权重：pyr_keep_lv=False（默认）时**重置所有加仓档位为 base_w**。
            # 这不是 bug —— 实测保留档位（True）会让杠杆长期维持在高位：
            #   无封顶 年化 28.72% / MDD −41.74% / 夏普 1.04（vs 重置版 34.72% / −25.58% / 1.37）
            #   → 重置 = 天然降杠杆风控；保留 = 杠杆失控
            if pyr_keep_lv:
                targets[nxt] = {stock_code: base_w * (1.0 + pyr_lv.get(stock_code, 0) * pyr_add) for stock_code in new_book}
            else:
                targets[nxt] = {stock_code: base_w for stock_code in new_book}
            if exits:
                exit_hints.setdefault(nxt, {}).update({stock_code: why for stock_code, why in exits})
            for code, earn_date, pub_g, period in entries:
                entry_meta[(code, nxt)] = {"earn_date": earn_date, "pub_g": pub_g,
                                           "period_text": period}
                if fill_intra:
                    o_px = open_np[day_index, col[code]] if open_np is not None else np.nan
                    m_px = ma_np[day_index, col[code]]
                    fx = (max(o_px, m_px) if (np.isfinite(o_px) and np.isfinite(m_px))
                          else np.nan)
                    entry_px[code] = float(fx) if np.isfinite(fx) else None
                    if np.isfinite(fx):
                        fill_px.setdefault(nxt, {})[code] = float(fx)
                elif fill_close:
                    c_px = close_np[day_index, col[code]]        # 收盘成交 → 成本基准也是收盘价
                    entry_px[code] = float(c_px) if np.isfinite(c_px) else None
                elif open_np is not None:
                    o_px = open_np[day_index + 1, col[code]]
                    entry_px[code] = float(o_px) if np.isfinite(o_px) else None
        book, prev_set = new_book, new_set

    n_stop = sum(len(value) for value in exit_hints.values())
    print(f"[et-signal] 持仓调度：{len(targets)} 个变更日，止损离场 {n_stop} 次，"
          f"入场 {len(entry_meta)} 笔，参数 {params}", flush=True)
    # ---- 波动率目标化 ----
    # 按「目标年化波动 / 持仓加权 60 日已实现波动」缩放总仓位，系数夹在 [0.3,1.5]。
    # 用 60 日而非 20 日：短周期波动度量在波动抬升时下降更快，会与趋势策略
    # 「波动上升常伴趋势加速」的逻辑冲突（Advisor Perspectives 指出的 tradeoff）。
    _vt = float(params.get("vol_target") or 0)
    if _vt > 0 and targets:
        _v60 = (close_df.astype("float64").pct_change()
                .rolling(60, min_periods=40).std().to_numpy("float64") * np.sqrt(252.0))
        _dp = {trade_date: day_index for day_index, trade_date in enumerate(trade_days)}
        _scaled = {}
        for _d, _tw in targets.items():
            _i = _dp.get(_d)
            _ws = float(sum(_tw.values()))
            if _i is None or _ws <= 0 or not _tw:
                _scaled[_d] = _tw
                continue
            _num = 0.0
            for _c, _w in _tw.items():
                _j = col.get(_c)
                if _j is not None and np.isfinite(_v60[_i, _j]):
                    _num += _w * _v60[_i, _j]
            _pv = _num / _ws if _num > 0 else np.nan
            _sc = float(np.clip(_vt / _pv, 0.3, 1.5)) if (np.isfinite(_pv) and _pv > 0) else 1.0
            _scaled[_d] = {_c: _w * _sc for _c, _w in _tw.items()}
        targets = _scaled

    return {"targets": targets, "exit_hints": exit_hints,
            "entry_meta": entry_meta, "status": status, "fill_px": fill_px}


def merge_funnel(breakouts: pd.DataFrame,
                 schedule_status: Mapping[Any, str]) -> pd.DataFrame:
    """事件漏斗：突破结果 + 是否真正入场（供 `result/events_funnel.csv`）。"""
    merged_df = breakouts.copy()
    merged_df["entry_status"] = [
        schedule_status.get((breakout_row.ts_code, breakout_row.earn_date),
                            "not_reached" if breakout_row.status == "breakout" else breakout_row.status)
        for breakout_row in merged_df.itertuples(index=False)]
    return merged_df


__all__ = ["DEFAULTS", "resolve_params", "moving_average", "find_breakouts",
           "build_schedule", "merge_funnel"]
