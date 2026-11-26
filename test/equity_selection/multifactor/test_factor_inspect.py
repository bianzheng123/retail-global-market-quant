# -*- coding: utf-8 -*-
"""因子看板只读检视层自检（`src/data/store/factor_inspect.py`）。

跑法：`python test/equity_selection/multifactor/test_factor_inspect.py`（`test/` 下不放 `__init__.py`）。

覆盖（全部用临时目录，不碰真实 `data/`）：
  ① `ic_stats` 的 `ic_mean / icir / ic_t_nw / n` 与直接调 `summarize_ic` **逐位一致**；
  ② 坏 JSON / 空序列被跳过并计入 `n_skipped`，不抛异常；
  ③ `ic_caches` 按「覆盖因子数 desc、时间 desc」排序，`span` 取自序列本身；
  ④ 缺面板的因子仍出现在 `catalog_rows` 里（`has_panel=False`），不允许静默消失；
  ⑤ `panel_meta` 的行/列/日期首末与 `panel_profile` 的有效列/分位（小 parquet 实写实读）；
  ⑥ 层边界：本模块源码不含 `timings` / `equity_selection` 的 import。
"""
import json
import os
import sys
import tempfile

import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.factor_operator.s3_single_filter.ic import summarize_ic  # noqa: E402
from data.store import factor_inspect as fi  # noqa: E402


def _pairs(days_values):
    return [[day, value] for day, value in days_values]


def _write_payload(path, rank, pearson=None, freq_name=None):
    """写一份与 s3 `screen_cache` 同结构的 IC payload。"""
    if freq_name:
        block = {"kind": "freq", "fr": freq_name, "series": rank,
                 "series_pearson": pearson or rank}
    else:
        block = {"kind": "daily",
                 "by_freq": {"daily": rank, "weekly": rank, "monthly": rank},
                 "by_freq_pearson": {"daily": pearson or rank,
                                     "weekly": pearson or rank,
                                     "monthly": pearson or rank}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"stamp": ["fake", 1, 1], "series": block}, handle, ensure_ascii=False)


_WRITE_ATTRS = {"to_parquet", "to_csv", "makedirs", "mkdir", "write_text", "write_bytes",
                "rmtree", "rename", "replace"}


def _write_calls(path):
    """AST 扫写盘调用（docstring 里提到这些词不算）。返回命中列表。"""
    import ast

    tree = ast.parse(open(path, encoding="utf-8").read())
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _WRITE_ATTRS:
            hits.append(func.attr)
        if isinstance(func, ast.Name) and func.id == "open":
            mode = ""
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                mode = str(node.args[1].value)
            for keyword in node.keywords:
                if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
                    mode = str(keyword.value.value)
            if any(flag in mode for flag in ("w", "a", "x", "+")):
                hits.append(f"open(mode={mode})")
    return hits


def main() -> int:
    ok = True

    def chk(name, condition, detail=""):
        nonlocal ok
        print(f"  {'✓' if condition else '✗'} {name}{(' ' + detail) if detail else ''}")
        if not condition:
            ok = False

    # 一条 24 期的日频 IC 序列（跨 2022/2023 两年）
    days = [f"2022{month:02d}{day:02d}" for month in (1, 2, 3) for day in (3, 10, 17, 24)]
    days += [f"2023{month:02d}{day:02d}" for month in (1, 2, 3) for day in (3, 10, 17, 24)]
    values = [0.01 * ((index * 7) % 5 - 2) for index in range(len(days))]
    values[0] = float("nan")                      # NaN 必须被 `_pairs` 剔除
    rank = _pairs(zip(days, values))

    with tempfile.TemporaryDirectory() as tmp:
        ic_dir = os.path.join(tmp, "ic")
        big_sig, small_sig = "aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"
        for fid in ("alpha_one", "alpha_two", "alpha_three"):
            _write_payload(os.path.join(ic_dir, big_sig, f"{fid}.json"), rank)
        _write_payload(os.path.join(ic_dir, small_sig, "alpha_one.json"), rank)
        with open(os.path.join(ic_dir, big_sig, "broken.json"), "w", encoding="utf-8") as handle:
            handle.write("{not json")
        _write_payload(os.path.join(ic_dir, big_sig, "empty.json"), [])
        _write_payload(os.path.join(ic_dir, big_sig, "zzz_retired.json"), rank)  # 声明里已下线

        # 隔离真实 data/：只认临时 IC 目录与假频率表
        fi.ic_root = lambda: ic_dir
        fi.freq_map = lambda: {"alpha_one": "daily", "alpha_two": "daily",
                               "alpha_three": "daily", "empty": "daily", "broken": "daily"}
        fi._IC_CACHE.clear()

        # ① 统计量与 summarize_ic 逐位一致
        stats = fi.ic_stats(big_sig)
        clean = _pairs(zip(days, values))          # NaN 已被剔除，与 `_series_of` 同口径
        expected = summarize_ic([value for _, value in clean], "alpha_one")
        got = stats["factors"]["alpha_one"]
        chk("ic_mean 与 summarize_ic 一致", got["ic_mean"] == expected["ic_mean"],
            f"{got['ic_mean']} vs {expected['ic_mean']}")
        chk("icir 与 summarize_ic 一致", got["icir"] == expected["icir"])
        chk("ic_t_nw 与 summarize_ic 一致", got["ic_t_nw"] == expected["ic_t_nw"])
        chk("n 与 summarize_ic 一致", got["n"] == expected["n"], f"{got['n']} vs {expected['n']}")
        chk("win_ratio = max(pos, 1-pos)",
            got["win_ratio"] == round(max(got["ic_pos_ratio"], 1 - got["ic_pos_ratio"]), 4))
        chk("Pearson 均值同期同值", got["ic_mean_pearson"] == got["ic_mean"])
        chk("逐年行覆盖 2022/2023",
            {row["year"] for row in stats["yearly"] if row["factor_id"] == "alpha_one"}
            == {"2022", "2023"})

        # ② 坏 JSON / 空序列 → skipped，不抛
        chk("坏 JSON 与空序列计入 skipped", stats["meta"]["n_skipped"] == 2,
            str(stats["meta"]["n_skipped"]))
        chk("未登记因子计入 orphans", stats["meta"]["orphans"] == 1, str(stats["meta"]["orphans"]))
        chk("其余因子照常返回", stats["meta"]["n_ic"] == 3, str(stats["meta"]["n_ic"]))

        # ③ 口径排序 + span
        caches = fi.ic_caches()
        chk("默认口径取覆盖最全的签名", caches["default"] == big_sig, caches["default"])
        chk("签名短码为前 8 位", caches["caches"][0]["short"] == big_sig[:8])
        # 首个观测日是 NaN（被剔除），所以 span 从下一个有效日开始
        chk("span 取自序列本身", caches["caches"][0]["span"] == ["20220110", "20230324"],
            str(caches["caches"][0]["span"]))

        # ④ 缺面板的因子仍在清单里
        fi._CATALOG_CACHE.clear()
        fi.panel_paths = lambda: {}
        catalog = fi.catalog_rows("equity")
        chk("声明清单非空", catalog["summary"]["n_total"] > 0, str(catalog["summary"]["n_total"]))
        chk("全部标为缺面板", catalog["summary"]["n_no_panel"] == catalog["summary"]["n_total"])
        chk("缺面板行仍带 factor_id", all(row["factor_id"] for row in catalog["rows"]))
        timing = fi.catalog_rows("timing")
        chk("择时线不统计面板（None）", timing["summary"]["n_panel"] is None)
        chk("择时线全部 has_panel=None",
            all(row["has_panel"] is None for row in timing["rows"]))

        # ⑤ 小 parquet：panel_meta / panel_profile
        panel_path = os.path.join(tmp, "factors", "behavior", "f_demo.parquet")
        os.makedirs(os.path.dirname(panel_path), exist_ok=True)
        frame = pd.DataFrame(
            {"000001.SZ": [1.0, 2.0, 3.0], "000002.SZ": [1.0, None, 5.0],
             "000003.SZ": [None, 9.0, None]},          # 末行 000003 为 NaN → 有效列应为 2
            index=["20240102", "20240103", "20240104"])
        frame.to_parquet(panel_path)
        fi.panel_paths = lambda: {"demo": panel_path}
        fi._META_CACHE.clear()
        fi._PROFILE_CACHE.clear()
        meta = fi.panel_meta("demo")
        chk("panel_meta 行数", meta["rows"] == 3, str(meta))
        chk("panel_meta 日期首末", (meta["start"], meta["end"]) == ("20240102", "20240104"), str(meta))
        profile = fi.panel_profile("demo", sample_cols=8)
        chk("panel_profile 最新截面有效数", profile["valid"] == 2, str(profile))
        chk("panel_profile 截面日期取 footer 末值", profile["date"] == "20240104", str(profile))
        chk("panel_profile 分位有序", profile["p10"] <= profile["p50"] <= profile["p90"])

    # ⑥ 层边界：AST 检查（docstring 里出现这些词不算）
    source = open(fi.__file__, encoding="utf-8").read()
    chk("不含 timings 策略层 import",
        "from timings" not in source and "import timings" not in source)
    chk("不含 equity_selection 策略层 import",
        "import equity_selection" not in source and "from equity_selection" not in source)
    chk("不含任何写盘调用（AST）", not _write_calls(fi.__file__))

    print("[factor_inspect] " + ("全绿" if ok else "有失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
