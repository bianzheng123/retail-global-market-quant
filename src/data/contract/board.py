# -*- coding: utf-8 -*-
"""`data.contract.board`：港美股**市场与板块口径**（唯一真身）。

本仓库只服务两个市场：`us`（美股）/ `hk`（港股）。A 股（`cn`）不在本仓库范围内，
其板块口径见 `retail-ashare-quant`。

## 为什么板块要用「全局名」

一个策略只服务一个市场，但配置里同时出现市场与板块。若只写 `main`，
`hk_main` 与 `cn_main` 会混淆。因此内部表示一律用**全局名**（`us_all` / `hk_main` / `hk_gem`），
市场内短名（`main` / `gem` / `all`）只允许出现在 `train.yaml`，解析期由
`normalize_boards_in(market, boards)` 拼前缀。

| 市场 | 全局名 | 短名 | 含义 | 代码规则 |
|---|---|---|---|---|
| us | `us_all` | `all` | 美股全市场（不按交易所切分） | 无后缀（`AAPL`） |
| hk | `hk_main` | `main` | 港股主板 | `.HK` 且代码不以 `08` 开头 |
| hk | `hk_gem` | `gem` | 港股 GEM | `.HK` 且代码以 `08` 开头 |

美股只有一块：策略不需要按 NYSE/NASDAQ 切分，市值与流动性过滤在池逻辑里做。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

#: 本仓库支持的市场（顺序即打印顺序）
MARKETS: Tuple[str, ...] = ("us", "hk")

MARKET_LABELS: Dict[str, str] = {"us": "美股", "hk": "港股"}

#: 各市场的全局板块名
US_BOARDS: Tuple[str, ...] = ("us_all",)
HK_BOARDS: Tuple[str, ...] = ("hk_main", "hk_gem")

MARKET_BOARDS: Dict[str, Tuple[str, ...]] = {"us": US_BOARDS, "hk": HK_BOARDS}

#: 全局板块并集
ALL_BOARDS: Tuple[str, ...] = US_BOARDS + HK_BOARDS

#: 反查：全局板块 -> 市场
BOARD_MARKET: Dict[str, str] = {
    board_name: market_name
    for market_name, board_names in MARKET_BOARDS.items()
    for board_name in board_names
}

BOARD_LABELS: Dict[str, str] = {
    "us_all": "美股全市场",
    "hk_main": "港股主板",
    "hk_gem": "港股 GEM",
}

#: 市场 -> 短名 -> 全局名（`train.yaml` 的写法）
MARKET_BOARD_SHORT: Dict[str, Dict[str, str]] = {
    "us": {"all": "us_all"},
    "hk": {"main": "hk_main", "gem": "hk_gem"},
}

#: 短名并集（`main` / `gem` 只在 hk 内唯一，`all` 只在 us 内唯一）
SHORT_BOARDS: Tuple[str, ...] = tuple(
    dict.fromkeys(short for market_name in MARKETS for short in MARKET_BOARD_SHORT[market_name])
)

SHORT_BOARD_MARKETS: Dict[str, Tuple[str, ...]] = {
    short: tuple(market_name for market_name in MARKETS if short in MARKET_BOARD_SHORT[market_name])
    for short in SHORT_BOARDS
}

#: 港股 GEM 代码前缀（`.HK` 后以 `08` 开头）
_HK_GEM_PREFIX = "08"


# =========================================================================== #
# 一、判定
# =========================================================================== #
def _split(code: Any) -> Tuple[str, str]:
    """ts_code -> (代码主体, 后缀大写)；无后缀返回 ("AAPL", "")。"""
    code_text = str(code).strip()
    if "." in code_text:
        numerator, _, suffix = code_text.rpartition(".")
        return numerator.upper(), suffix.upper()
    return code_text.upper(), ""


def market_of_code(code: Any) -> Optional[str]:
    """ts_code -> `us` / `hk` / None（空代码、无法识别或 A 股后缀）。

    规则：`.HK` = 港股；**无后缀 = 美股**（项目契约：美股用 tushare 格式 `AAPL`，不带后缀）。
    `.SH` / `.SZ` / `.BJ` 属于 A 股，本仓库返回 None（不是本仓库标的）。
    """
    numerator, suffix = _split(code)
    if not numerator:
        return None
    if suffix == "HK":
        return "hk"
    if suffix:
        return None                       # 其它后缀（含 A 股 .SH/.SZ/.BJ）不是本仓库股票
    return "us"


def board_of(code: Any) -> Optional[str]:
    """ts_code -> 全局板块名（`us_all` / `hk_main` / `hk_gem` / None）。

    **零 IO 纯代码规则**：港股按 `.HK` + 代码段，美股（无后缀）= 唯一板块 `us_all`。
    """
    market = market_of_code(code)
    if market is None:
        return None
    numerator, _ = _split(code)
    if market == "us":
        return "us_all"
    return "hk_gem" if numerator.startswith(_HK_GEM_PREFIX) else "hk_main"


def board_component_of(code: Any) -> Optional[str]:
    """`board_of` 的旧名（历史调用点用「股票属于哪个板块」的语义）。"""
    return board_of(code)


def market_of_board(board: Any) -> str:
    """全局板块名 -> 市场（`hk_gem` -> `hk`）。"""
    return BOARD_MARKET[normalize_board(board)]


def boards_of_market(market: Any) -> Tuple[str, ...]:
    """市场 -> 该市场的板块元组（非法市场直接报错）。"""
    key = market_key(market)
    return MARKET_BOARDS[key]


def market_key(market: Any) -> str:
    """校验并归一市场名（`us` / `hk`）；非法值 SystemExit 并列出可选值。"""
    key = str(market).strip().lower()
    if key not in MARKETS:
        raise SystemExit(f"[board] 未知市场 {market!r}（本仓库只支持 {list(MARKETS)}）")
    return key


# =========================================================================== #
# 二、归一（全局名 ↔ 市场内短名）
# =========================================================================== #
def normalize_board(board: Any) -> str:
    """全局板块名归一（大小写/空白），非法值 SystemExit 并指路。"""
    key = str(board).strip().lower()
    if key in BOARD_MARKET:
        return key
    if key in SHORT_BOARD_MARKETS:
        owners = SHORT_BOARD_MARKETS[key]
        raise SystemExit(
            f"[board] {board!r} 是**市场内短名**（属于 {list(owners)} 市场），"
            f"内部表示只认全局名：{_full_names_of_short(key)}"
        )
    raise SystemExit(f"[board] 未知板块 {board!r}（可选 {list(ALL_BOARDS)}）")


def _full_names_of_short(short: str) -> Tuple[str, ...]:
    return tuple(
        f"{market_name}_{short}" for market_name in SHORT_BOARD_MARKETS.get(short, ())
    )


def normalize_boards(boards: Iterable) -> Tuple[str, ...]:
    """板块列表（全局名 / 逗号串）-> 去重保序的全局板块名元组。"""
    if boards is None:
        return ()
    if isinstance(boards, str):
        items = [part for part in boards.replace("，", ",").split(",") if part.strip()]
    else:
        items = list(boards)
    out = []
    for item in items:
        key = str(item).strip().lower()
        if not key:
            continue
        one = normalize_board(key)
        if one not in out:
            out.append(one)
    return tuple(out)


def normalize_board_in(market: Any, board: Any) -> str:
    """市场内短名 / 全局名 -> 全局板块名（校验归属一致）。"""
    key = market_key(market)
    text = str(board).strip().lower()
    short_map = MARKET_BOARD_SHORT[key]
    if text in short_map:
        return short_map[text]
    full = normalize_board(text)
    if BOARD_MARKET[full] != key:
        raise SystemExit(
            f"[board] 板块 {board!r} 属于 {BOARD_MARKET[full]}，但 market={key!r}"
        )
    return full


def normalize_boards_in(market: Any, boards: Iterable) -> Tuple[str, ...]:
    """市场 + 短名列表 -> 去重保序的全局板块名元组（`train.yaml` 的解析入口）。"""
    if boards is None:
        return ()
    if isinstance(boards, str):
        items = [part for part in boards.replace("，", ",").split(",") if part.strip()]
    else:
        items = list(boards)
    out = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        one = normalize_board_in(market, text)
        if one not in out:
            out.append(one)
    return tuple(out)


def short_boards_of(short: Any) -> Tuple[str, ...]:
    """短名 -> 它在各市场的全局名（`main` → `hk_main`），报错文案用。"""
    return _full_names_of_short(str(short).strip().lower())


def board_label(board: Any) -> str:
    """全局板块名 -> 中文标签（报告/邮件用）。"""
    key = normalize_board(board)
    return BOARD_LABELS.get(key, key)


# =========================================================================== #
# 三、组合
# =========================================================================== #
def same_market(boards: Iterable) -> Optional[str]:
    """板块列表所属市场；跨市场混选返回 None（一个策略只服务一个市场）。"""
    markets = {BOARD_MARKET.get(b) for b in normalize_boards(boards)}
    markets.discard(None)
    return markets.pop() if len(markets) == 1 else None


def market_of_boards(boards: Iterable, market: Any = None) -> str:
    """板块列表 + 可选**显式市场** -> 该池所属市场。

    · 只给板块：反查唯一市场，跨市场混选报错；
    · 只给市场：校验合法后返回；
    · 都给：两者必须一致。
    """
    derived = same_market(boards) if boards else None
    if market is None:
        if derived is None:
            raise SystemExit(f"[board] 板块 {list(boards)} 无法判定唯一市场")
        return derived
    key = market_key(market)
    if derived is not None and derived != key:
        raise SystemExit(f"[board] 板块 {list(boards)} 属于 {derived}，与 market={key!r} 不一致")
    return key


def board_filter(boards: Any) -> "callable":
    """返回 code -> bool 的板块过滤谓词（未知板块名直接报错）。"""
    comps = set(normalize_boards(boards))
    if not comps:
        raise SystemExit("[board] board_filter 的板块列表为空")

    def _pred(code: Any) -> Any:
        return board_of(code) in comps

    return _pred


__all__ = [
    "ALL_BOARDS", "BOARD_LABELS", "BOARD_MARKET",
    "HK_BOARDS", "MARKET_BOARDS", "MARKET_BOARD_SHORT", "MARKET_LABELS", "MARKETS",
    "SHORT_BOARDS", "SHORT_BOARD_MARKETS", "US_BOARDS",
    "board_component_of", "board_filter", "board_label", "board_of", "boards_of_market",
    "market_key", "market_of_boards", "market_of_code",
    "normalize_board", "normalize_board_in", "normalize_boards", "normalize_boards_in",
    "same_market", "short_boards_of",
]
