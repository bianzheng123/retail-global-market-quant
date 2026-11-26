# -*- coding: utf-8 -*-
"""data.store.screen_cache：**筛选结果缓存**（派生资产，可重建）的落盘实现 —— 表级 JSON 缓存。

台账：`docs/01_运维/数据_数据集清单_目录级.md` §2.1c（`DATA-ANCHOR: cache/screen`）。本模块是数据层库件（无 CLI）：
2026-11-15 从 `equity_selection/multifactor/s3_single_filter/cache.py` 迁来——「把派生结果按签名
落盘、按签名清理」属数据层职责；**缓存哪些统计量、签名里放哪些输入**属策略口径，由调用方决定。

筛选结果磁盘缓存：把「只依赖因子面板 + 池 + 窗口 + 预处理」的**纯计算结果**落盘，
参数微调后重跑时直接复用，避免每次都把 621 个因子从头算一遍。

## 为什么需要它

全量筛选（621 候选 / 2856 训练日）实测 39.7 分钟，但改 `min_inc_icir` / `max_factors` /
`corr_threshold` 这类参数时，第 1 步 IC（518s）与第 3 步分层（294s）的输入**一个比特都没变**。
把它们缓存下来，这类重跑只付「真正变了的环节」的代价。

## 缓存什么、不缓存什么

| 表 | 内容 | 关键输入（进签名） |
|---|---|---|
| `ic` | 单因子**多档原始 IC 序列**（不含统计量与 pass） | 面板 stamp / 窗口 / 池 / 预处理 / 频率 / predict_days |
| `strat` | 分层 detail + summary + 逐年行 | 上面 + `stride_periods` / `judge_periods`(四档) / `n_groups` / `mono_min` / 判定档 |
| `inc` | 增量裁决单轮单候选的裁决结果 | 候选集 stamp / 正交口径 / 阈值 / `RESID_BATCH` / **已选前缀** |
| `corr` | 第 4 步的相关矩阵 + VIF + 堆叠相关 | 诊断集 stamp / `window_days` 与取样日 / `min_overlap_stocks` |

**`ic` 表刻意不缓存统计量与 `pass`**：`summarize_values`（IC 均值/ICIR/NW-t/胜率）在 2856 个
浮点上只要 ~1ms，而阈值（`ic_spearman_abs` / `ic_pearson_abs` / `pos_min`）会被反复调；缓存原始序列
让「只改阈值」也能命中，重算统计量的代价可以忽略（621 因子合计 <1s）。
`inc` 表按**已选前缀**入键：`max_factors` 从 5 调到 10 时前 5 轮全部命中、只算新增轮次。

## 签名与失效

签名 = `sha1(规范化 JSON)`，由调用方把**所有影响该表结果的输入**放进去（面板 `mtime+size`、
窗口首末 + 期数 + 日期摘要、池定义、预处理生效值、频率配置、该表相关阈值、`CACHE_VERSION`）。
任何一项变化 → 新签名目录，旧目录原样保留（不做部分失效，避免「命中一半」的口径混用）。
`CACHE_VERSION` 是**口径版本闸门**：算法或默认口径变了必须手工 +1，否则旧缓存会被误用。

## 开关与清理

```
**没有开关**（2026-11-08 起）：结果缓存恒启用、根目录固定 `data/cache/screen`。
要它失效，改阈值/口径即可（签名会变），不需要环境变量。

python test/equity_selection/multifactor/test_screen_cache.py
python scripts/fetch.py screen-cache
python scripts/fetch.py screen-cache --clear --table ic      # 只清某张表
python scripts/fetch.py screen-cache --clear                 # 全清
python scripts/fetch.py screen-cache --clear --sig <sig>     # 只清某签名
```

**不是数据资产**：`data/cache/s3_single_filter/` 是可随时重建的派生缓存，删掉只影响下次耗时、
不影响任何结论（`docs/01_运维/数据_数据集清单_目录级.md` 里按「可重建缓存」登记）。
"""
from __future__ import annotations

import json
import os
import shutil
from typing import Any, Dict, Iterable, List, Optional

# 签名原语的真身下沉在 `common.util.cache_key`（2026-11-08）：`data/store/panel_cache.py` 也用
# 同一套算法。这里只做 re-export + 把 `CACHE_VERSION` 钉进 `signature`，保持调用方
# （`payload.py` / `screening.py` / `s4_group_filter` 两处）的
# `scache.signature(...)` / `scache.path_stamp(...)` 调用点零改动。
from common.util.cache_key import (  # noqa: F401 - 公开名 re-export，供调用方沿用 scache.*
    canonical, digest, path_stamp, stamps,
)
from common.util.cache_key import json_default as _json_default
from common.util.cache_key import signature as _signature

#: 口径版本闸门。以下任一变化必须 +1：`_rank_axis1` / `run_ic_vectorized` / `stratify_factor` /
#: `residualize*` / `xsec_corr_mean` / `xsec_vif` 的**数值口径**，或它们默认参数的含义。
CACHE_VERSION = 1

#: 表名（一张表一个子目录，各自一套签名）
TABLES = ("ic", "strat", "inc", "corr", "stab")


# --------------------------------------------------------------------------- #
# 一、根目录与开关
# --------------------------------------------------------------------------- #
def enabled() -> bool:
    """结果缓存**恒启用**（2026-11-08 起不再有开关）。

    理由同预处理缓存：它是纯加速件，正常永远该开；做成可配项只会让人以为「关掉更准」。
    """
    return True


def cache_root() -> str:
    """缓存根目录（**固定** `<data/cache>/screen`；2026-11-08 起不再有 `SCREEN_CACHE_DIR`）。"""
    from data.store import paths as config
    return os.path.join(config.CACHE, "screen")


# --------------------------------------------------------------------------- #
# 二、输入指纹与签名
# --------------------------------------------------------------------------- #
# `path_stamp` / `stamps` / `canonical` / `digest` / `_json_default` 已在文件头从
# `common.util.cache_key` re-export（原语真身只有一份），这里只剩把口径版本钉进签名。
def signature(*parts: Any) -> str:
    """把若干输入拼成 16 位十六进制签名（本模块的 `CACHE_VERSION` 自动参与）。

    与 `data.store.panel_cache` 共用同一套原语，但**版本闸门互相独立**：
    改筛选口径（`CACHE_VERSION`）不该让预处理缓存失效，反之亦然。
    """
    return _signature(*parts, version=CACHE_VERSION)


# --------------------------------------------------------------------------- #
# 三、缓存本体
# --------------------------------------------------------------------------- #
def _slug(key: str) -> str:
    """键 → 安全文件名（保留字母数字与 `@_-`，其余换成 `_`，尾部追短哈希防重名）。"""
    raw = str(key)
    safe = "".join(ch if (ch.isalnum() or ch in "@_-.") else "_" for ch in raw)
    if safe != raw:
        safe = f"{safe[:60]}_{digest(raw)[:8]}"
    return safe[:120]


class ScreenCache:
    """一张表一套签名的磁盘缓存；`get` 未命中返回 None、`put` 原子写。"""

    def __init__(self, root: Optional[str] = None, enabled_: Optional[bool] = None) -> Any:
        self.root = root or cache_root()
        self._enabled = enabled() if enabled_ is None else bool(enabled_)
        self.hit: Dict[str, int] = {table_name: 0 for table_name in TABLES}
        self.miss: Dict[str, int] = {table_name: 0 for table_name in TABLES}
        self.write: Dict[str, int] = {table_name: 0 for table_name in TABLES}

    # ---- 状态 ----
    @property
    def enabled(self) -> bool:
        return self._enabled

    def disable(self) -> Any:
        """本进程后续读写全部跳过（用于「缓存读出错就整轮退化为直算」的兜底）。"""
        self._enabled = False

    def table_dir(self, table: str, sig: str) -> str:
        return os.path.join(self.root, table, sig)

    # ---- 读写 ----
    def get(self, table: str, sig: str, key: str) -> Any:
        if not self._enabled:
            self.miss[table] = self.miss.get(table, 0) + 1
            return None
        fp = os.path.join(self.table_dir(table, sig), _slug(key) + ".json")
        try:
            with open(fp, "r", encoding="utf-8") as file_handle:
                payload = json.load(file_handle)
        except (OSError, ValueError):
            self.miss[table] = self.miss.get(table, 0) + 1
            return None
        self.hit[table] = self.hit.get(table, 0) + 1
        return payload

    def put(self, table: str, sig: str, key: str, payload: Any) -> None:
        if not self._enabled:
            return
        dir_path = self.table_dir(table, sig)
        try:
            os.makedirs(dir_path, exist_ok=True)
            fp = os.path.join(dir_path, _slug(key) + ".json")
            temp_path = fp + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as file_handle:
                json.dump(payload, file_handle, ensure_ascii=False, default=_json_default)
            os.replace(temp_path, fp)
        except OSError:
            # 缓存写失败不影响主流程（只影响下次是否命中），静默降级并停用本进程缓存
            self._enabled = False
            return
        self.write[table] = self.write.get(table, 0) + 1

    # ---- 观测 ----
    def summary(self) -> str:
        """一行可读统计（写日志用）。"""
        parts = []
        for table_name in TABLES:
            if self.hit.get(table_name) or self.miss.get(table_name):
                parts.append(f"{table_name} {self.hit.get(table_name, 0)}/{self.hit.get(table_name, 0) + self.miss.get(table_name, 0)}")
        if not parts:
            return "缓存未参与"
        tot_h = sum(self.hit.values())
        tot_m = sum(self.miss.values())
        return (f"{' '.join(parts)}（总命中 {tot_h}/{tot_h + tot_m}，"
                f"写入 {sum(self.write.values())}）")

    @property
    def any_hit(self) -> bool:
        return any(self.hit.values())


# --------------------------------------------------------------------------- #
# 四、清理
# --------------------------------------------------------------------------- #
def clear(table: Optional[str] = None, sig: Optional[str] = None,
          root: Optional[str] = None) -> int:
    """删除缓存，返回删除的目录数。

    table=None 表示所有表；sig=None 表示该表下所有签名。
    """
    base = root or cache_root()
    if not os.path.isdir(base):
        return 0
    tables = [table] if table else list(TABLES)
    n = 0
    for table_name in tables:
        tdir = os.path.join(base, table_name)
        if not os.path.isdir(tdir):
            continue
        if sig:
            target = os.path.join(tdir, sig)
            if os.path.isdir(target):
                shutil.rmtree(target, ignore_errors=True)
                n += 1
        else:
            shutil.rmtree(tdir, ignore_errors=True)
            n += 1
    return n


def stats(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """列出每张表每个签名的条目数与占用（字节，按文件大小近似）。"""
    base = root or cache_root()
    out = []
    for table_name in TABLES:
        tdir = os.path.join(base, table_name)
        if not os.path.isdir(tdir):
            continue
        for sig in sorted(os.listdir(tdir)):
            sdir = os.path.join(tdir, sig)
            if not os.path.isdir(sdir):
                continue
            files = [file_handle for file_handle in os.listdir(sdir) if file_handle.endswith(".json")]
            size = sum(os.path.getsize(os.path.join(sdir, file_handle)) for file_handle in files)
            out.append({"table": table_name, "sig": sig, "entries": len(files), "mb": size / 1e6})
    return out


# --------------------------------------------------------------------------- #
# 说明（无入口函数）
# --------------------------------------------------------------------------- #
# `--table` / `--sig` / `--clear` 的取值校验与「清理 vs 打印统计」分派都属入口层，
# 见 `scripts/fetch.py screen-cache`；本模块提供 `stats()` / `clear()` / `cache_root()`。
# 自检不在本模块：断言见 `test/equity_selection/multifactor/test_screen_cache.py`。
