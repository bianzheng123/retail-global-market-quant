# -*- coding: utf-8 -*-
"""data.store.panel_cache：预处理后面板的**磁盘缓存**（派生资产，可重建）。

台账：`docs/01_运维/数据_数据集清单_目录级.md` §2.1d（`DATA-ANCHOR: cache/prep`）。本模块是数据层库件（无 CLI）：
2026-11-15 从 `equity_selection/multifactor/s2_preprocess/disk_cache.py` 迁来——落盘格式、占用预算、
清理与统计属数据层职责；**签名里放哪些预处理口径**由调用方算好传进来（本模块不认识预处理算子，
因此 `base_signature` 收 `prep_snapshot` 而不是 `prep_cfg`）。

预处理结果的**磁盘缓存**：把「逐日截面 MAD 去极值 +（可选）行业/市值中性」算完的面板按签名整份落盘，
跨进程、跨次运行复用，避免每次筛选/合成都把同一批因子重算一遍。

## 为什么需要它

预处理本身不贵（单因子全区间实测约 0.76s），但它被**反复调用**：

| 调用方 | 每因子一次筛选里的调用次数 |
|---|---|
| 第 1 步 IC（`workers._worker_ic`） | 1 |
| 第 3 步分层（主进程内，面板装载走 IO 线程池预取） | 1 |
| 第 4 阶段相关/VIF 堆叠（`workers.stack_factor`，同上） | 1 |
| 增量裁决（`converge`，每轮扫全部候选，约 28 轮） | ~28 |
| 折外确认（`converge`，每折重读同一批） | 折数 |

而 fork 出的子进程**内存必然是空的**（`_G` 靠 fork 继承，但任何进程内缓存都不跨 fork），
所以「进程内缓存」在 worker 侧命中率恒为 0；只有磁盘能跨进程复用。

## 缓存什么、不缓存什么

只缓存**预处理之后**的面板（float32 数组 + 轴标签），原始因子值一律不进缓存——
每次未命中都从 `data/cache/factors/` 直读、即用即弃。

## 签名与失效（唯一真身）

```
PREP_CACHE_VERSION                     # 口径版本闸门：算子数值口径变了必须 +1
+ 列集指纹（排序后 columns 的 sha1）
+ prep.summary(table) 整表逐因子快照（per_factor：每因子 winsorize/size_neutralize/industry_neutralize）
+ 市值面板 [mtime, size]（仅当 neutralize.size 为真——市值中性依赖它，漏了就会用旧值）
+ 行业归属表 [mtime, size]（仅当 neutralize.industry 为真——行业表补数后残差会变）
+ 频率采样配置（freq / mode；freq.apply 在预处理之前、影响数值）
+ 窗口（首日 / 末日 / 行数）
-------------------------------- 以上构成 base_sig（同一次筛选的所有因子共用）----
+ 因子面板 [mtime, size]  →  只进**文件名**（<fid>_<stamp摘要>.npz）
```

**窗口为什么不进「分份」逻辑**：`winsorize_rows` 与 `size_neutral_rows` 都是**逐行独立**
算子，因此「全窗口算一次再按行切」与「先切行再算」在 float32 上逐元素等价（自检有断言）。
所以同一因子在一次筛选里只落**一份**全窗口结果，IC（全训练段）、分层（采样日）、
相关（末尾 120 天）、增量/折外（全训练段）都从这一份里切行——体积因此只有 16MB/因子，
而不是 3~4 倍。

**列集不可切片复用**：市值中性按行内有效列做回归，列集一变残差就变，所以列集进签名
（筛选的 `pool_cols` 与合成的 `universe` 因此各存一份，互不命中）。

**因子面板指纹只进文件名**：面板被重建后 stamp 变 → 文件名变 → 老文件自然不再被命中
（成为孤儿，等手工清理），不需要遍历校验。

## 开关与清理

```
**没有开关**（2026-11-08 起）：磁盘缓存恒启用、根目录固定 `data/cache/prep`、
软熔断固定 `DEFAULT_MAX_GB=100`。要临时不写缓存，直接删该目录即可。
```

**不是数据资产**：`data/cache/prep/` 是可随时重建的派生缓存，删掉只影响下次耗时、
不影响任何结论（`docs/01_运维/数据_数据集清单_目录级.md` 里按「可重建缓存」登记）。
清理由 `python scripts/fetch.py prep-cache` 提供（打印占用 / `--sig`、`--fid` 精确定位 / `--clear`）。

## 与筛选结果缓存的分工

`data/cache/screen/`（`data/store/screen_cache.py`）缓存的是**统计结果**（IC 序列/分层判定/
增量裁决/相关矩阵），`data/cache/prep/` 缓存的是**因子数值本身**。两者签名完全独立：
改阈值只会让 screen 缓存失效，预处理缓存照常命中。
"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common.util.cache_key import digest, path_stamp, signature

#: 预处理口径版本闸门。以下任一变化必须 +1：`winsorize_rows` / `size_neutral_rows` /
#: `industry_neutral_rows` / `apply` 的**数值口径**（含 MAD 换算系数、回归形式、
#: 三步的执行顺序、skipped 行的处理方式），或 `prep.summary()` 的键含义。
#: v2（2026-11-16）：`neutralize` 由列表改为两个显式布尔 + 新增行业中性一步。
PREP_CACHE_VERSION = 2

#: 软熔断：占用超过该值只停写并告警一次，**绝不删除任何文件**。
#: 2026-11-21 由 80 提到 100：用户口径是「不超过 100GB 就不担心写满」
#: （原误落成 80，实测 527 臂批量重跑一次就顶到 80.01GB 触发停写）。
DEFAULT_MAX_GB = 100.0
#: 磁盘余量下限（GB）：低于它停止写入，避免把盘写满拖垮其它环节（行情/日志）。
MIN_FREE_GB = 10.0

_EXT = ".npz"
_MANIFEST = "_manifest.json"

# ---- 进程内状态（fork 后每个子进程各自一份，只用于日志与熔断）----
_STATS: Dict[str, int] = {"hit": 0, "miss": 0, "write": 0, "write_bytes": 0}
#: 根目录已用字节（首次写入时扫描一次，之后本地累加；fork 后各进程独立扫描）。
_ROOT_BYTES: Optional[int] = None
#: 一旦越限/写失败就本进程停写（不打断主流程）。
_WRITE_DISABLED = False


# --------------------------------------------------------------------------- #
# 一、开关与根目录
# --------------------------------------------------------------------------- #
def enabled() -> bool:
    """磁盘缓存**恒启用**（2026-11-08 起不再有开关）。

    为什么删掉 `SCREEN_PREP_CACHE`：它是纯加速件的排查口，正常永远该开——做成可配项
    只会让人误以为「关掉更准」。要临时不写缓存，直接删 `data/cache/prep/` 目录即可。
    """
    return True


def cache_root() -> str:
    """缓存根目录（**固定** `<data/cache>/prep`；2026-11-08 起不再有 `SCREEN_PREP_CACHE_DIR`）。"""
    if _TEST_ROOT:
        return _TEST_ROOT
    from data.store import paths as config
    return os.path.join(config.CACHE, "prep")


def ensure_root() -> str:
    """建根目录并返回它。

    必须存在的原因有两个：① `np.savez` 不会自动建父目录；
    ② `scripts/check_data_doc.py` 要求台账里非 offline 的 `DATA-ANCHOR: cache/prep`
    在磁盘上真实存在（否则体检报「锚点指向的路径不存在」）。
    """
    root = cache_root()
    os.makedirs(root, exist_ok=True)
    return root


def _max_bytes() -> int:
    """软熔断阈值（字节）——**固定** `DEFAULT_MAX_GB`（2026-11-08 起不再读环境变量）。

    用户口径：「只认缓存空间最大值 12GB」指的是**内存**预算（`strategy_equity_selection.para.single_filter.memory_gb`），
    磁盘侧 2026-11-21 由 80GB 提到 **100GB**（用户口径「不超过 100GB 就不担心写满」）、不设参数；
    超限只停写、不删任何文件。
    """
    gb = DEFAULT_MAX_GB if _TEST_MAX_GB is None else _TEST_MAX_GB
    return int(max(gb, 0.0) * 1024 ** 3)


# ---- 自检专用注入（**不是用户配置面**：没有 env、没有 yaml，生产恒为固定值）----
_TEST_ROOT: Optional[str] = None
_TEST_MAX_GB: Optional[float] = None


def set_cache_root(path: Optional[str]) -> None:
    """**仅供自检隔离**：把根目录指到临时目录；`None` = 恢复 `<data/cache>/prep`。"""
    global _TEST_ROOT
    _TEST_ROOT = None if path is None else os.path.abspath(path)


def set_max_gb(gb: Optional[float]) -> None:
    """**仅供自检**：临时覆盖软熔断阈值；`None` = 恢复 `DEFAULT_MAX_GB`。"""
    global _TEST_MAX_GB
    _TEST_MAX_GB = None if gb is None else float(gb)


def _fmt_bytes(n: float) -> str:
    """字节 → 人读（<1MB 用 KB，避免日志里全是 `0MB` 看不出量级）。"""
    n = float(n)
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f}GB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.1f}MB"
    if n >= 1024:
        return f"{n / 1024:.0f}KB"
    return f"{int(n)}B"


# --------------------------------------------------------------------------- #
# 二、签名
# --------------------------------------------------------------------------- #
def cols_signature(columns: Sequence[str]) -> str:
    """列集指纹（排序后取摘要）——**必须**进签名：列集不同则残差不同，不可复用。"""
    return digest(sorted(str(column_name) for column_name in columns))


def base_signature(prep_snapshot: Any, *, window: Any, columns: Any,
                   mv_stamp: Any=None, ind_stamp: Any=None, freq_cfg: Any=None) -> str:
    """阶段级签名：同一次筛选/合成的**所有因子共用**这一个签名。

    参数
    ----
    prep_snapshot : 预处理生效值（`preprocess_core.summary(table)` 的返回，整表逐因子快照）。
                    **由调用方算好传入**：本模块属数据层，不得 import 策略侧的预处理算子。
    window   : `(首日, 末日, 行数)` —— 缓存的是这一整段窗口
    columns  : 本次的列集（长表用 `cols_signature` 折成指纹）
    mv_stamp : 市值面板 `[mtime, size]`；`neutralize.size` 为假时传 None
    ind_stamp : 行业归属表 `[mtime, size]`；`neutralize.industry` 为假时传 None
    freq_cfg : 频率采样配置（`{"freq":…, "mode":…}`）或 None

    注意**不含 fid 与因子面板指纹**：fid 与面板指纹进文件名（见 `entry_path`），
    这样一次筛选只产生一个目录、621 个文件，而不是 621 个各含 1 个文件的目录。
    """
    return signature(
        {"prep": dict(prep_snapshot or {})},
        {"cols": cols_signature(columns)},
        {"mv": list(mv_stamp) if mv_stamp else None},
        {"ind": list(ind_stamp) if ind_stamp else None},
        {"freq": dict(freq_cfg) if freq_cfg else None},
        {"window": [str(window[0]), str(window[1]), int(window[2])]},
        version=PREP_CACHE_VERSION,
    )


def _slug(key: str) -> str:
    """键 → 安全文件名（保留字母数字与 `_-`，其余换成 `_`，尾部追短哈希防重名）。"""
    raw = str(key)
    safe = "".join(ch if (ch.isalnum() or ch in "_-.") else "_" for ch in raw)
    if safe != raw:
        safe = f"{safe[:60]}_{digest(raw)[:8]}"
    return safe[:80]


def entry_path(base_sig: str, fid: str, panel_stamp: Any=None) -> str:
    """单个因子的缓存文件：`<root>/<base_sig>/<fid>_<面板指纹摘要>.npz`。

    `panel_stamp` 为 `[mtime, size]`（`path_stamp` 的返回）：变了就是新文件名，
    老文件自然不再命中（孤儿，等手工清理）。传 None 时后缀固定为 `nofp`，
    用于测试或面板不存在的场景。
    """
    tag = digest(list(panel_stamp))[:8] if panel_stamp else "nofp"
    return os.path.join(cache_root(), str(base_sig), f"{_slug(fid)}_{tag}{_EXT}")


# --------------------------------------------------------------------------- #
# 三、读 / 写
# --------------------------------------------------------------------------- #
def load(base_sig: str, fid: str, panel_stamp: Any=None
         ) -> Optional[Tuple[np.ndarray, List[str], List[str]]]:
    """读缓存 → `(arr float32, index, columns)`；未命中/损坏返回 None（静默）。

    返回的是**全窗口**数组，调用方自行按目标 `benchmark`/`columns` 切片。
    """
    if not enabled():
        _STATS["miss"] += 1
        return None
    fp = entry_path(base_sig, fid, panel_stamp)
    try:
        with np.load(fp, allow_pickle=False) as z:
            # 键名必须与 `store()` 写入的一致：`store` 存的是 `array_data` + `meta`
            # （2026-11-19 修：此前这里读 `z["arr"]`，每次都 KeyError → 静默 miss，
            #  磁盘缓存形同虚设，全量筛选每次重算）
            array_data = np.asarray(z["array_data"], dtype="float32")
            meta = json.loads(str(z["meta"].item()))
    except (OSError, ValueError, KeyError):
        _STATS["miss"] += 1
        return None
    _STATS["hit"] += 1
    return (array_data, [str(axis_label) for axis_label in meta.get("index") or []],
            [str(axis_label) for axis_label in meta.get("columns") or []])


def store(base_sig: str, fid: str, panel_stamp: Any, index: Sequence[str],
          columns: Sequence[str], array_data: np.ndarray, *, meta: Optional[dict] = None) -> bool:
    """原子写一份缓存；返回是否真的写成功。

    写失败（磁盘满/权限/熔断）只停写本进程，**不抛错**——缓存是加速件，
    不能因为它挂掉整个筛选。
    """
    global _WRITE_DISABLED, _ROOT_BYTES
    if not enabled() or _WRITE_DISABLED:
        return False
    fp = entry_path(base_sig, fid, panel_stamp)
    payload = np.ascontiguousarray(array_data, dtype="float32")
    need = int(payload.nbytes)
    if not _budget_ok(need):
        return False
    try:
        dir_path = os.path.dirname(fp)
        os.makedirs(dir_path, exist_ok=True)
        temp_path = fp + f".{os.getpid()}.tmp.npz"
        meta_obj = {
            "fid": str(fid),
            "index": [str(axis_label) for axis_label in index],
            "columns": [str(axis_label) for axis_label in columns],
            "dtype": "float32",
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **(meta or {}),
        }
        np.savez(temp_path, array_data=payload,
                 meta=np.array(json.dumps(meta_obj, ensure_ascii=False)))
        os.replace(temp_path, fp)
        _write_manifest(dir_path, base_sig, meta_obj)
    except OSError as exc:                       # 磁盘满 / 权限 / 路径过长
        _WRITE_DISABLED = True
        print(f"[prep-cache] ⚠️ 写缓存失败，本进程停止写入（不影响结果）：{exc}", flush=True)
        return False
    _STATS["write"] += 1
    _STATS["write_bytes"] += need
    if _ROOT_BYTES is not None:
        _ROOT_BYTES += need
    return True


def _budget_ok(add_bytes: int) -> bool:
    """软熔断判定：总占用 + 本次 ≤ 上限，且磁盘剩余 ≥ `MIN_FREE_GB`。

    越限**只停写并告警一次**，不删任何已有缓存——用户口径是「不超过 100GB 就不担心写满」，
    所以这里不做自动淘汰，避免「刚跑热就被清空」。
    """
    global _WRITE_DISABLED, _ROOT_BYTES
    limit = _max_bytes()
    if limit <= 0:
        return True                              # 显式设 0 = 不设上限（用户自己管）
    if _ROOT_BYTES is None:
        _ROOT_BYTES = _dir_bytes(cache_root())
    if _ROOT_BYTES + int(add_bytes) > limit:
        _WRITE_DISABLED = True
        print(f"[prep-cache] ⚠️ 缓存占用 {_fmt_bytes(_ROOT_BYTES)} + 本次 "
              f"{_fmt_bytes(add_bytes)} 超过上限 {_fmt_bytes(limit)}"
              f"（上限 {DEFAULT_MAX_GB:g}GB）→ 本进程停止写入，已有缓存不动；"
              "清理：`python scripts/fetch.py prep-cache --clear`", flush=True)
        return False
    try:
        free = shutil.disk_usage(cache_root()).free
    except OSError:
        return True
    if free - int(add_bytes) < MIN_FREE_GB * 1024 ** 3:
        _WRITE_DISABLED = True
        print(f"[prep-cache] ⚠️ 磁盘剩余 {_fmt_bytes(free)} 低于余量护栏 "
              f"{MIN_FREE_GB:.0f}GB → 本进程停止写入缓存（不影响结果）", flush=True)
        return False
    return True


def _write_manifest(dir_path: str, base_sig: str, meta_obj: dict) -> None:
    """目录级索引（观测用）：**只记签名元信息，不记文件清单**。

    为什么不记文件清单：多个 worker 会并发写同一目录，读-改-写必然丢更新。
    只记「这份目录代表哪个签名」就足够 `stats()` 免开 npz 显示窗口与预处理快照，
    条目数由 `os.listdir` 现数。

    **不能走 `common.util.io.save_json`**：`common.util.io._resolve` 会把 `data/` 下的 `.json`
    写路径重定向成 `.parquet`（见 `src/common/util/io/files.py:32-52`），manifest 会被写成
    伪 parquet。这里裸写 + `os.replace`。
    """
    fp = os.path.join(dir_path, _MANIFEST)
    if os.path.exists(fp):
        return                                   # 目录已登记过，内容幂等，省一次 IO
    payload = {
        "base_sig": str(base_sig),
        "window": meta_obj.get("window"),
        "n_columns": len(meta_obj.get("columns") or []),
        "prep": meta_obj.get("prep"),
        "freq": meta_obj.get("freq"),
        "written_at": meta_obj.get("written_at"),
    }
    try:
        temp_path = fp + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as file_handle:
            json.dump(payload, file_handle, ensure_ascii=False, sort_keys=True)
        os.replace(temp_path, fp)
    except OSError:
        pass                                     # manifest 只影响观测，写不上不算错


# --------------------------------------------------------------------------- #
# 四、统计与清理
# --------------------------------------------------------------------------- #
def _dir_bytes(root: str) -> int:
    """目录递归占用（字节）；不存在返回 0。"""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                continue
    return total


def stats(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """按 `base_sig` 汇总：条目数、占用 MB、窗口、列数、预处理快照。"""
    base = root or cache_root()
    out: List[Dict[str, Any]] = []
    if not os.path.isdir(base):
        return out
    for base_sig in sorted(os.listdir(base)):
        dir_path = os.path.join(base, base_sig)
        if not os.path.isdir(dir_path):
            continue
        files = [file_handle for file_handle in os.listdir(dir_path) if file_handle.endswith(_EXT)]
        if not files:                            # 只剩 manifest 的空目录不算缓存（清理后即消失）
            continue
        size = 0
        for name in files:
            try:
                size += os.path.getsize(os.path.join(dir_path, name))
            except OSError:
                continue
        man: Dict[str, Any] = {}
        mfp = os.path.join(dir_path, _MANIFEST)
        if os.path.exists(mfp):
            try:
                with open(mfp, "r", encoding="utf-8") as file_handle:
                    man = json.load(file_handle) or {}
            except (OSError, ValueError):
                man = {}
        out.append({
            "base_sig": base_sig, "entries": len(files), "mb": size / 1e6,
            "window": man.get("window"), "n_columns": man.get("n_columns"),
            "prep": man.get("prep"), "freq": man.get("freq"),
            "written_at": man.get("written_at"),
        })
    return out


def clear(base_sig: Optional[str] = None, fid: Optional[str] = None,
          root: Optional[str] = None) -> int:
    """删除缓存，返回删除的文件/目录数。

    `base_sig=None` = 全清；给了 `base_sig` 不给 `fid` = 删该签名整个目录；
    同时给 `base_sig` 与 `fid` = 只删该因子的所有面板指纹版本（含旧 stamp 的孤儿）。
    """
    base = root or cache_root()
    if not os.path.isdir(base):
        return 0
    if base_sig is None:
        n = 0
        for name in os.listdir(base):
            dir_path = os.path.join(base, name)
            if os.path.isdir(dir_path):
                shutil.rmtree(dir_path, ignore_errors=True)
                n += 1
        return n
    dir_path = os.path.join(base, str(base_sig))
    if not os.path.isdir(dir_path):
        return 0
    if fid is None:
        shutil.rmtree(dir_path, ignore_errors=True)
        return 1
    # 精确到「同名因子」：文件名是 `<slug>_<8位stamp摘要>.npz`，所以按**最后一段下划线**
    # 切开比对。用 `startswith(slug + "_")` 会把 `alpha_b` 当成 `alpha` 的同族误删。
    want = _slug(fid)
    n = 0
    for name in os.listdir(dir_path):
        if not name.endswith(_EXT):
            continue
        stem = name[: -len(_EXT)]
        if stem.rsplit("_", 1)[0] != want:
            continue
        try:
            os.remove(os.path.join(dir_path, name))
            n += 1
        except OSError:
            pass
    # 该签名目录下已无任何因子 → 连目录一起删（否则 `stats()` 会留一行 0 条目的空壳）
    if not [file_handle for file_handle in os.listdir(dir_path) if file_handle.endswith(_EXT)]:
        shutil.rmtree(dir_path, ignore_errors=True)
    return n


def stats_snapshot() -> Dict[str, Any]:
    """本进程计数快照（`hit`/`miss`/`write`/`write_bytes`/`disabled`）。

    只反映**当前进程**：fork 出的 worker 各有一份，父进程看不到子进程的数字。
    """
    return {**_STATS, "disabled": bool(_WRITE_DISABLED)}


def summary() -> str:
    """本进程一行统计（写日志用）。注意 fork 后各子进程各自计数，父进程看不到子进程的。"""
    tot = _STATS["hit"] + _STATS["miss"]
    if not tot and not _STATS["write"]:
        return "预处理磁盘缓存未参与"
    state = "已停写" if _WRITE_DISABLED else "可写"
    return (f"预处理磁盘缓存（本进程）命中 {_STATS['hit']}/{tot}，"
            f"写入 {_STATS['write']} 份 / {_fmt_bytes(_STATS['write_bytes'])}（{state}）")


def reset_stats() -> None:
    """重置本进程状态（每轮筛选开头调用；**不影响磁盘内容**）。

    同时清掉「已停写」标志：新一轮重新判定预算，否则上一轮因磁盘紧张停写、
    这一轮腾出空间后仍然写不进去（要重启进程才能恢复）。
    """
    global _ROOT_BYTES, _WRITE_DISABLED
    for stat_name in _STATS:
        _STATS[stat_name] = 0
    _ROOT_BYTES = None
    _WRITE_DISABLED = False


__all__ = [
    "PREP_CACHE_VERSION", "DEFAULT_MAX_GB", "MIN_FREE_GB",
    "enabled", "cache_root", "ensure_root",
    "base_signature", "cols_signature", "entry_path",
    "load", "store", "stats", "clear", "summary", "stats_snapshot", "reset_stats",
    "path_stamp",
]
