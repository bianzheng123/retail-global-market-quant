# -*- coding: utf-8 -*-
"""validation.backtest.panel：行情宽表**一次性张量化上卡**（`MarketPanel`）。

回测的路径依赖决定了逐日循环无法消除，但「每天重新切 DataFrame」可以彻底消除：
本模块把全部行情与可成交性掩码在构造时一次性转成显卡上的定长张量，
逐日推进只做 `(B, N)` 与 `(N,)` 的广播运算。

## 张量清单

| 字段 | 形状 | dtype | 语义 |
|---|---|---|---|
| `gap` | (T, N) | float64 | 隔夜段 `open_t / prev_close - 1`；NaN = 该股当日无数据 |
| `intra` | (T, N) | float64 | 日内段 `close_t / open_t - 1`；**NaN ⇔ 当日不可成交**（停牌/缺数据） |
| `ret` | (T, N) | float64 | 收盘到收盘 `close_t / close_{t-1} - 1`（非执行日的收益来源） |
| `open` / `close` / `prev_close` | (T, N) | float64 | 价格（只用于 trade_log 与盘中口径） |
| `fill_px` | (T, N) | float64 | 盘中触发价（`fill_at="intraday"` 用） |
| `up` / `down` | (T, N) | bool | 开盘涨停买不进 / 开盘跌停卖不出（`validation.backtest.limits`） |
| `delist` | (T, N) | bool | 当日已退市（`delist_date <= t`） |

NaN 不丢：原始 NaN 保留在 `*_raw` 里，收益矩阵另存 `nan→0` 的副本（`R` 后缀），
同时给出 `valid` 掩码。运算时**先乘掩码再归约**，避免 NaN 污染整行求和
（与旧实现逐个 `np.isfinite` 跳过等价，但不需要 Python 循环）。

## 为什么 float64

回测是 `T≈2856` 次复利累乘，float32 的相对误差会累积到年化指标上（项目里 float32
只用于 rank/排序）。显存代价：`T≈2856 × N≈4227 × 8B ≈ 96MB/张`，7 张约 0.7GB，3090 充裕。

## 无 GPU 直接失败

构造时调 `common.util.gpu.require_cuda()`（不是 import 时），与项目「GPU 唯一路径、不做 numpy 回退」
约定一致；`scripts/smoke.py` 的 import 面检查因此不受影响。
"""
from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np

from common.util import gpu

__all__ = ["MarketPanel"]


def _as_bool_np(value_array: Any, shape: tuple[int, int], fill: bool, name: str) -> np.ndarray:
    """任意形态 → `(T, N)` bool 数组（None 时用 `fill` 填满）。"""
    if value_array is None:
        return np.full(shape, fill, dtype=bool)
    array_value = np.asarray(value_array)
    if array_value.shape != shape:
        raise SystemExit(f"[validation.backtest.panel] {name} 形状 {array_value.shape} ≠ {(shape)}")
    return array_value.astype(bool, copy=False)


def _as_f64_np(value_array: Any, shape: tuple[int, int], name: str) -> Optional[np.ndarray]:
    """任意形态 → `(T, N)` float64 数组（None 原样返回 None）。"""
    if value_array is None:
        return None
    array_value = np.asarray(value_array, dtype="float64")
    if array_value.shape != shape:
        raise SystemExit(f"[validation.backtest.panel] {name} 形状 {array_value.shape} ≠ {(shape)}")
    return np.ascontiguousarray(array_value)


class MarketPanel:
    """一只回测共用的行情与可成交性张量包（构造一次、常驻显存、可被多条权重序列共享）。

    参数（全部为 `(T, N)` numpy 数组，行 = trade_days 升序，列 = codes 升序）：
      gap / intra : 必需，开盘成交口径的两段收益
      ret         : 非执行日收盘到收盘收益；None 时由 `(1+gap)(1+intra)-1` 推导
      open/close/prev_close/fill_px : 只用于 trade_log 与盘中口径，可缺
      up/down     : 涨跌停掩码（见 `validation.backtest.limits.flags_to_masks`）
      delist      : 退市掩码（缺省全 False）
    """

    def __init__(self, trade_days: Sequence[str], codes: Sequence[str],
                 gap: Any, intra: Any, *,
                 ret: Any = None, open_px: Any = None, close_px: Any = None,
                 prev_close: Any = None, fill_px: Any = None,
                 up: Any = None, down: Any = None,
                 delist: Any = None, device: Any = None) -> None:
        self.trade_days = [str(trade_date) for trade_date in trade_days]
        self.codes = [str(stock_code) for stock_code in codes]
        if not self.trade_days or not self.codes:
            raise SystemExit("[validation.backtest.panel] trade_days / codes 不能为空")
        if any(self.trade_days[i] >= self.trade_days[i + 1]
               for i in range(len(self.trade_days) - 1)):
            raise SystemExit("[validation.backtest.panel] trade_days 必须严格升序（YYYYMMDD）")
        shape = (len(self.trade_days), len(self.codes))
        self.day_index = {trade_date: i for i, trade_date in enumerate(self.trade_days)}
        self.code_index = {stock_code: j for j, stock_code in enumerate(self.codes)}

        # 回测**固定走 CUDA**（2026-11-08）：折间已改为纯串行，不存在 fork 后建 CUDA 的场景，
        # 因此设备路径只有一条；`device` 形参只为测试显式覆盖保留（生产路径不传）。
        self.device = device if device is not None else gpu.require_cuda()
        torch_mod = gpu.torch()

        gap_np = _as_f64_np(np.asarray(gap, dtype="float64"), shape, "gap")
        intra_np = _as_f64_np(np.asarray(intra, dtype="float64"), shape, "intra")
        if ret is None:
            ret_np = (1.0 + gap_np) * (1.0 + intra_np) - 1.0
        else:
            ret_np = _as_f64_np(ret, shape, "ret")

        def _up(array_value: Any) -> np.ndarray:
            """numpy → 设备 float64 张量。"""
            return torch_mod.from_numpy(array_value).to(self.device, torch_mod.float64)

        # ---- 收益（原始 NaN 保留）+ 归零副本 + 有效掩码 ----
        self.gap_raw = _up(gap_np)
        self.intra_raw = _up(intra_np)
        self.ret_raw = _up(ret_np)
        self.gap_ok = torch_mod.isfinite(self.gap_raw)
        self.intra_ok = torch_mod.isfinite(self.intra_raw)
        self.ret_ok = torch_mod.isfinite(self.ret_raw)
        self.gap = torch_mod.nan_to_num(self.gap_raw, nan=0.0)
        self.intra = torch_mod.nan_to_num(self.intra_raw, nan=0.0)
        self.ret = torch_mod.nan_to_num(self.ret_raw, nan=0.0)

        # ---- 价格（可选） ----
        def _opt(name: str, array_value: Any) -> Any:
            a = _as_f64_np(array_value, shape, name)
            return None if a is None else torch_mod.nan_to_num(_up(a), nan=0.0)

        self.open_px = _opt("open_px", open_px)
        self.close_px = _opt("close_px", close_px)
        self.fill_px = _opt("fill_px", fill_px)
        if prev_close is not None:
            self.prev_close = _opt("prev_close", prev_close)
        elif self.close_px is not None:                        # 由收盘价 shift(1) 推出
            prev = torch_mod.zeros_like(self.close_px)
            prev[1:] = self.close_px[:-1]
            self.prev_close = prev
        else:
            self.prev_close = None

        # ---- 掩码 ----
        self.no_open = ~self.intra_ok                           # NaN ⇔ 当日不可成交
        self.up = self._bool(_as_bool_np(up, shape, False, "up"))
        self.down = self._bool(_as_bool_np(down, shape, False, "down"))
        self.delist = self._bool(_as_bool_np(delist, shape, False, "delist"))

        # 设备只有一条路径（恒 CUDA），日志不再分支；实际设备直接打出来（测试传 cpu 时可核对）。
        print(f"[backtest] {gpu.describe()}；行情 {shape[0]} 天 × {shape[1]} 只"
              f"（float64，约 {self.bytes_used() / 1e6:.0f}MB，device={self.device}）", flush=True)

    # ------------------------------------------------------------------ #
    def _bool(self, array_value: np.ndarray) -> bool:
        """numpy bool → 设备 bool 张量。"""
        return gpu.torch().from_numpy(array_value).to(self.device, gpu.torch().bool)

    def bytes_used(self) -> int:
        """常驻显存估算（字节，含收益/价格/掩码；给日志与 batch 预算用）。"""
        torch_mod = gpu.torch()
        total = 0
        for name in ("gap_raw", "intra_raw", "ret_raw", "gap", "intra", "ret",
                     "open_px", "close_px", "prev_close", "fill_px"):
            attr_value = getattr(self, name, None)
            if isinstance(attr_value, torch_mod.Tensor):
                total += attr_value.numel() * attr_value.element_size()
        for name in ("up", "down", "no_open", "delist"):
            total += getattr(self, name).numel()
        return total

    @property
    def shape(self) -> tuple[int, int]:
        """`(T, N)`。"""
        return len(self.trade_days), len(self.codes)

    def __len__(self) -> int:
        """交易日数 T。"""
        return len(self.trade_days)

    def __repr__(self) -> str:
        row_count, n = self.shape
        return (f"MarketPanel(T={row_count}, N={n}, "
                f"{self.trade_days[0]}~{self.trade_days[-1]}, device={self.device})")

    # ------------------------------------------------------------------ #
    # 从 DataFrame 构造（调用方最常用的入口）
    # ------------------------------------------------------------------ #
    @classmethod
    def from_frames(cls, trade_days: Sequence[str], gap: Any, intra: Any, *,
                    ret: Any = None, open_px: Any = None,
                    close_px: Any = None, prev_close: Any = None,
                    fill_px: Any = None,
                    limit_map: Optional[dict] = None,
                    delist_map: Optional[dict] = None,
                    codes: Optional[Iterable[str]] = None,
                    device: Any = None) -> "MarketPanel":
        """从宽表 DataFrame / 旧式 dict 装配 `MarketPanel`（**旧参数 → 新张量的唯一适配点**）。

        · `gap` / `intra` / `ret` / `open_px` / `close_px` / `prev_close`：DataFrame，
          以 `trade_days` 为 index、`codes` 为 columns；index/columns 会按需 reindex 对齐；
        · `fill_px`：`{日: {code: 价}}` 稀疏 dict（盘中口径）；
        · `limit_map`：`{日: {"up": set, "down": set}}`（`validation.backtest.limits.build_limit_flags`）；
        · `delist_map`：`{code: 'YYYYMMDD'}`。
        · **成分股不在这里**：逐日成分股由 `BacktestInput.universe` 提供（2026-11-02 起）。
        """
        days = [str(trade_date) for trade_date in trade_days]
        if codes is None:
            codes = list(getattr(gap, "columns", []))
        codes = [str(stock_code) for stock_code in codes]
        shape = (len(days), len(codes))

        def _mat(payload: Any, name: str) -> Optional[np.ndarray]:
            """DataFrame / ndarray → 对齐后的 (T,N) float64 数组（缺列 = NaN）。"""
            if payload is None:
                return None
            if hasattr(payload, "reindex"):
                return np.asarray(payload.reindex(index=days, columns=codes).to_numpy(dtype="float64"))
            return np.asarray(payload, dtype="float64")

        gap_np = _mat(gap, "gap")
        intra_np = _mat(intra, "intra")
        ret_np = _mat(ret, "ret")
        open_np = _mat(open_px, "open_px")
        close_np = _mat(close_px, "close_px")
        prev_np = _mat(prev_close, "prev_close")

        # 下标映射只建一次（2026-11-02 性能修复）：原实现把 `{x: k for k, x in enumerate(codes)}`
        # 建在**内层循环**里——每只股票重建一次 5000+ 键的字典；4080 天 × ≈4000 只 = 千万级
        # 字典构造，实测让 `from_frames` 从秒级涨到 **30 分钟以上**（回测阶段"卡死"的真凶）。
        day_pos = {str(day_text): k for k, day_text in enumerate(days)}
        code_pos = {str(code_text): k for k, code_text in enumerate(codes)}

        fill_np = None
        if fill_px:
            fill_np = np.full(shape, np.nan, dtype="float64")
            for trade_date, row in fill_px.items():
                i = day_pos.get(str(trade_date))
                if i is None:
                    continue
                for stock_code, cell_value in (row or {}).items():
                    j = code_pos.get(str(stock_code))
                    if j is not None and cell_value is not None:
                        fill_np[i, j] = float(cell_value)

        up_np = down_np = None
        if limit_map:
            up_np = np.zeros(shape, dtype=bool)
            down_np = np.zeros(shape, dtype=bool)
            from validation.backtest.limits import flags_to_masks
            up_np, down_np = flags_to_masks(limit_map, days, codes)

        dl_np = None
        if delist_map:
            dl_np = np.zeros(shape, dtype=bool)
            for stock_code, delist_date in delist_map.items():
                j = code_pos.get(str(stock_code))
                if j is None or not delist_date:
                    continue
                k0 = len(days)
                for i, day in enumerate(days):
                    if day >= str(delist_date):
                        k0 = i
                        break
                if k0 < len(days):
                    dl_np[k0:, j] = True

        return cls(days, codes, gap_np, intra_np, ret=ret_np,
                   open_px=open_np, close_px=close_np, prev_close=prev_np,
                   fill_px=fill_np, up=up_np, down=down_np,
                   delist=dl_np, device=device)
