# -*- coding: utf-8 -*-
"""预处理结果磁盘缓存自检（`src/data/store/panel_cache.py`）。

跑法：`python test/equity_selection/multifactor/test_prep_cache.py`（本目录不放 `__init__.py`）。

覆盖四组：

1. **等价性（最重要）**：「全窗口预处理后按行切片」与「先切片再预处理」在
   float32 上逐位相等——整个「只存一份全窗口、体积省 3 倍」的方案就建立在这条上。
   边界必须覆盖：NaN、整行全空、市值截面方差为零、有效样本 < `min_n`（该行走 skipped 分支）。
2. **签名**：同输入同签名；列集 / 窗口 / 预处理配置 / 市值指纹 任一变化即变。
3. **读写与失效**：往返一致（含 NaN）；面板 stamp 变即不命中；关缓存不读也不写。
4. **护栏与运维**：软熔断只停写不删文件；预装装不下时整段不装；`clear` 三种粒度生效。

不依赖真实行情：面板在临时目录现造，市值面板用内存 DataFrame 注入 `_G["prep_context"]`。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402
from equity_selection.multifactor.s2_preprocess import preprocess_core as prep  # noqa: E402
from data.store import panel_cache as dc  # noqa: E402
from equity_selection.multifactor.s3_single_filter import panel_io  # noqa: E402
from equity_selection.multifactor.s3_single_filter.state import _G  # noqa: E402

FID = "testfactor_prep"
DAYS = [f"2020{n:04d}" for n in range(101, 141)]     # 40 个「交易日」（只需有序唯一）
COLS = [f"00000{i}.SZ" for i in range(1, 9)]        # 8 只


def _make_panel() -> pd.DataFrame:
    """造一份带各种边界的因子面板（NaN / 全空行 / 常数行 / 长尾值）。"""
    rng = np.random.default_rng(7)
    arr = rng.normal(size=(len(DAYS), len(COLS))).astype("float32")
    arr[0, :] = np.nan                               # 整行全空
    arr[1, :] = 1.0                                  # 常数行：MAD=0，去极值必须原样返回
    arr[2, 0] = np.nan
    arr[2, 1] = 1e6                                  # 长尾：必须被 clip 到 MAD 边界
    arr[3, :4] = np.nan                              # 只有 4 个有效值（< min_n → 市值中性整行跳过）
    return pd.DataFrame(arr, index=DAYS, columns=COLS, dtype="float32")


def _make_lnmv() -> pd.DataFrame:
    """对数市值：最后 5 天做成常数（截面方差≈0 → 必须整行跳过回归）。"""
    rng = np.random.default_rng(11)
    arr = rng.normal(4.0, 1.0, size=(len(DAYS), len(COLS)))
    arr[-5:, :] = 3.0
    return pd.DataFrame(arr, index=DAYS, columns=COLS, dtype="float32")


def _write_panel(df: pd.DataFrame, root: str) -> str:
    """写一份临时因子面板（parquet），返回路径。临时目录不在 data/ 下，不会被重定向。"""
    fp = os.path.join(root, f"f_{FID}.parquet")
    df.to_parquet(fp)
    return fp


def _setup_g(fp: str, cfg: dict, lnmv: pd.DataFrame, window, mv_stamp=None):
    """把最小状态注入 `_G`（`panel_io` 只读这几项）。"""
    _G.clear()
    _G.update({
        "paths": {FID: fp},
        "prep_cfg": cfg,
        "prep_context": {"lnmv": lnmv},
        "prep_window": list(window),
        "prep_mv_stamp": mv_stamp,
        "prep_stats": None,
        "freq_cfg": None,
        "prep_sig_cache": {},
    })


def _direct(df: pd.DataFrame, index, cfg: dict, lnmv: pd.DataFrame) -> pd.DataFrame:
    """改造前路径：先切片再预处理（不碰缓存）。"""
    sub = df.reindex(index=index, columns=list(df.columns))
    return prep.apply(sub, cfg, {"lnmv": lnmv}, fid=FID, stats={})


def _eq(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.index) != list(b.index) or list(a.columns) != list(b.columns):
        return False
    return bool(np.array_equal(a.to_numpy("float32"), b.to_numpy("float32"), equal_nan=True))


def main() -> int:
    ok = True
    # 2026-11-19：逐因子口径表（真身 config/factor_library）；这里只造 FID 一个因子
    cfg = {FID: {"winsorize": {"enabled": True, "k": 3.0},
                 "size_neutralize": {"enabled": False, "min_n": 20},
                 "industry_neutralize": {"enabled": False, "min_group": 5}}}
    df = _make_panel()
    lnmv = _make_lnmv()

    with tempfile.TemporaryDirectory() as tmp:
        # 2026-11-08：磁盘缓存的三个 env 已删（恒启用 / 固定目录 / 固定 80GB），
        # 自检改用模块级注入（`set_cache_root` / `set_max_gb`）做隔离，生产路径没有这些入口。
        dc.set_cache_root(os.path.join(tmp, "prep"))
        dc.set_max_gb(None)
        panel_io.set_prewarm_mb(None)
        dc.reset_stats()
        dc.ensure_root()
        fp = _write_panel(df, tmp)
        _setup_g(fp, cfg, lnmv, DAYS)
        panel_io.prewarm_clear()

        # ---------- 1. 等价性：全窗口切行 == 子窗口直算 ----------
        subs = {
            "整段": DAYS,
            "末尾5天": DAYS[-5:],
            "隔天采样": DAYS[::3],
            "单日": [DAYS[10]],
            "首日全空行": [DAYS[0]],
            "常数行": [DAYS[1]],
            "少样本行": [DAYS[3]],
        }
        for name, idx in subs.items():
            got = panel_io._load_panel(FID, idx, COLS)          # 未命中 → 全窗口算 + 落盘
            want = _direct(df, idx, cfg, lnmv)
            if not _eq(got, want):
                print(f"[prep_cache] ✗ 等价性失败（首次/{name}）：全窗口切行 ≠ 子窗口直算")
                ok = False
        n_files = len([f for f in os.listdir(os.path.join(dc.cache_root(), os.listdir(dc.cache_root())[0]))
                       if f.endswith(".npz")]) if os.path.isdir(dc.cache_root()) else 0
        if n_files != 1:
            print(f"[prep_cache] ✗ 同一因子应只落 1 份全窗口缓存，实际 {n_files} 份"
                  "（多份说明按调用窗口分份了，体积会翻 3~4 倍）")
            ok = False

        # 第二次：清空预装后应命中磁盘，结果必须与直算仍逐位一致
        panel_io.prewarm_clear()
        for name, idx in subs.items():
            got = panel_io._load_panel(FID, idx, COLS)
            want = _direct(df, idx, cfg, lnmv)
            if not _eq(got, want):
                print(f"[prep_cache] ✗ 等价性失败（磁盘命中/{name}）")
                ok = False
        if dc.stats_snapshot()["hit"] < 1:
            print("[prep_cache] ✗ 第二次调用未命中磁盘缓存")
            ok = False

        # ---------- 1b. 市值中性开启（默认 train.yaml 是关的，必须显式覆盖回归分支） ----------
        # 这一支最容易出问题：`size_neutral_rows` 的残差依赖**行内有效列样本集**，
        # 若「全窗口切行」与「子窗口直算」的样本集不同（例如窗口外行的列参与了对齐），
        # 数值就会分叉。这里逐位比对，覆盖「末尾常数市值（方差≈0 → 跳过）」与
        # 「只有 4 个有效值（< min_n → 跳过）」两类 skipped 行。
        cfg_size = prep.resolve_table({FID: {**cfg[FID],
                                             "size_neutralize": {"enabled": True, "min_n": 20}}})
        _setup_g(fp, cfg_size, lnmv, DAYS, mv_stamp=[123.0, 456])
        panel_io.prewarm_clear()
        dc.reset_stats()
        for name, idx in {"整段": DAYS, "末尾5天": DAYS[-5:], "少样本行": [DAYS[3]],
                          "隔天采样": DAYS[::3]}.items():
            got = panel_io._load_panel(FID, idx, COLS)
            want = _direct(df, idx, cfg_size, lnmv)
            if not _eq(got, want):
                print(f"[prep_cache] ✗ 等价性失败（市值中性/{name}）")
                ok = False
        # 市值指纹必须进签名：补数后市值变了，旧残差不能复用
        _G["prep_sig_cache"] = {}
        sig_a = panel_io._base_sig(COLS)
        _G["prep_sig_cache"] = {}
        _G["prep_mv_stamp"] = [999.0, 999]
        sig_b = panel_io._base_sig(COLS)
        if sig_a is None or sig_a == sig_b:
            print("[prep_cache] ✗ 市值面板指纹未进 panel_io 的缓存签名")
            ok = False
        _setup_g(fp, cfg, lnmv, DAYS)              # 复位成默认配置，后续用例继续用
        panel_io.prewarm_clear()
        dc.reset_stats()

        # ---------- 2. 签名 ----------
        s1 = dc.base_signature(cfg, window=(DAYS[0], DAYS[-1], len(DAYS)), columns=COLS)
        s2 = dc.base_signature(dict(cfg), window=(DAYS[0], DAYS[-1], len(DAYS)), columns=COLS)
        if s1 != s2:
            print("[prep_cache] ✗ 同配置的签名不稳定")
            ok = False
        if s1 == dc.base_signature(cfg, window=(DAYS[0], DAYS[-1], len(DAYS)),
                                   columns=COLS[:-1]):
            print("[prep_cache] ✗ 列集变化未改变签名（列集不同残差不同，必须失效）")
            ok = False
        if s1 == dc.base_signature(cfg, window=(DAYS[0], DAYS[-2], len(DAYS) - 1),
                                   columns=COLS):
            print("[prep_cache] ✗ 窗口变化未改变签名")
            ok = False
        cfg2 = {FID: {**cfg[FID],
                      "winsorize": {"enabled": True, "k": float(cfg[FID]["winsorize"]["k"]) + 1.0}}}
        if s1 == dc.base_signature(cfg2, window=(DAYS[0], DAYS[-1], len(DAYS)), columns=COLS):
            print("[prep_cache] ✗ 预处理参数变化未改变签名")
            ok = False
        if s1 == dc.base_signature(cfg, window=(DAYS[0], DAYS[-1], len(DAYS)), columns=COLS,
                                   mv_stamp=[1.0, 123]):
            print("[prep_cache] ✗ 市值面板指纹未参与签名（补数后会用旧市值）")
            ok = False

        # ---------- 3. 读写与失效 ----------
        sig = dc.base_signature(cfg, window=(DAYS[0], DAYS[-1], len(DAYS)), columns=COLS)
        arr = df.to_numpy("float32")
        stamp = dc.path_stamp(fp)
        if not dc.store(sig, FID, stamp, DAYS, COLS, arr, meta={"probe": 1}):
            print("[prep_cache] ✗ 写缓存失败")
            ok = False
        got = dc.load(sig, FID, stamp)
        if got is None or not np.array_equal(got[0], arr, equal_nan=True) \
                or got[1] != DAYS or got[2] != COLS:
            print("[prep_cache] ✗ 往返不一致（数组或轴标签）")
            ok = False
        if dc.load(sig, FID, [1.0, 999]) is not None:
            print("[prep_cache] ✗ 面板 stamp 变化后仍命中（应为新文件名、旧文件不再被读到）")
            ok = False
        if dc.load(dc.base_signature(cfg, window=(DAYS[0], DAYS[-1], len(DAYS)),
                                     columns=COLS, freq_cfg={"freq": "weekly"}),
                   FID, stamp) is not None:
            print("[prep_cache] ✗ 频率采样配置不同仍命中")
            ok = False

        # 注：「关缓存」用例已于 2026-11-08 删除——磁盘缓存改成恒启用（`enabled()` 恒 True），
        # 不再有可关闭的路径可测。

        # ---------- 4. 软熔断：只停写、不删文件 ----------
        dc.set_max_gb(0.000001)                                  # 1KB，必然超限
        dc.reset_stats()
        n_before = len(dc.stats())
        wrote = dc.store(sig, "another_factor", [9.0, 9], DAYS, COLS, arr)
        if wrote:
            print("[prep_cache] ✗ 超限时仍写入（软熔断应只停写）")
            ok = False
        if len(dc.stats()) != n_before:
            print("[prep_cache] ✗ 软熔断删除了已有缓存（只允许停写，不允许删）")
            ok = False
        if not dc.stats_snapshot()["disabled"]:
            print("[prep_cache] ✗ 超限后未进入停写状态")
            ok = False
        dc.set_max_gb(None)
        dc.reset_stats()

        # ---------- 5. 预装：装不下整段不装 ----------
        _setup_g(fp, cfg, lnmv, DAYS)
        panel_io.prewarm_clear()
        panel_io.set_prewarm_mb(0)                               # 0 = 关闭预装（预算不足）
        n = panel_io.prewarm([FID], DAYS, COLS, "自检")
        if n != 0 or panel_io._PREWARM_STATS["fill"] != 0:
            print("[prep_cache] ✗ 预算不足时仍预装（应整段不装）")
            ok = False
        panel_io.set_prewarm_mb(None)
        n = panel_io.prewarm([FID], DAYS, COLS, "自检")
        if n != 1 or panel_io._PREWARM_STATS["fill"] != 1:
            print("[prep_cache] ✗ 预算充足时未预装")
            ok = False
        panel_io.prewarm_clear()

        # ---------- 6. 清理三种粒度 ----------
        dc.clear()                                   # 先清掉前面各用例（含市值中性那份）留下的目录
        sig = dc.base_signature(cfg, window=(DAYS[0], DAYS[-1], len(DAYS)), columns=COLS)
        dc.store(sig, FID, stamp, DAYS, COLS, arr)
        dc.store(sig, FID + "_b", stamp, DAYS, COLS, arr)
        if dc.clear(base_sig=sig, fid=FID) != 1:
            print("[prep_cache] ✗ 按 (签名, 因子) 清理未删到文件")
            ok = False
        if dc.load(sig, FID, stamp) is not None:
            print("[prep_cache] ✗ 清理后仍能读到该因子")
            ok = False
        if dc.load(sig, FID + "_b", stamp) is None:
            print("[prep_cache] ✗ 按因子清理误删了其它因子（粒度错了）")
            ok = False
        if dc.clear(base_sig=sig) != 1 or dc.stats():
            print("[prep_cache] ✗ 按签名整目录清理失败（应无残留）")
            ok = False
        dc.store(sig, FID, stamp, DAYS, COLS, arr)
        if dc.clear() < 1:
            print("[prep_cache] ✗ 全清失败")
            ok = False

    _G.clear()
    panel_io.prewarm_clear()
    dc.set_cache_root(None)
    print("[prep_cache] ✓ self-test 通过" if ok else "[prep_cache] 失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
