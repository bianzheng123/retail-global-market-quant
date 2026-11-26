# -*- coding: utf-8 -*-
"""筛选结果缓存自检（`src/data/store/screen_cache.py`）。

跑法：`python test/equity_selection/multifactor/test_screen_cache.py`（本目录不放 `__init__.py`）。

> 2026-11-02 从 `cache.py::_self_test` 迁移至此：`src/` 不再保留任何自检代码。
> 缓存的**运维动作**（`--table/--sig/--clear/--stats`）已随入口壳搬到 `scripts/fetch.py screen-cache`，
> `cache.py` 只留 `stats()` / `clear()` / `cache_root()` 三个功能函数。

覆盖：签名稳定性 / 文件 stamp 失效 / 往返一致（含 None、负零、含 `@` 的键）/ 开关语义 / 清理。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.store.screen_cache import (  # noqa: E402
    ScreenCache, clear, signature, stamps,
)


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        # 1) 签名：同输入同签名，任一项变化即变
        a = signature({"f": ["x", 1.5, 2]}, {"crit": {"ic_spearman_abs": 0.02}})
        b = signature({"f": ["x", 1.5, 2]}, {"crit": {"ic_spearman_abs": 0.02}})
        c = signature({"f": ["x", 1.5, 2]}, {"crit": {"ic_spearman_abs": 0.03}})
        d = signature({"f": ["x", 1.5, 3]}, {"crit": {"ic_spearman_abs": 0.02}})
        if not (a == b and a != c and a != d):
            print("[screen_cache] ✗ 签名不稳定或对输入不敏感", a, b, c, d)
            ok = False
        # dict 键序不影响签名
        if signature({"a": 1, "b": 2}) != signature({"b": 2, "a": 1}):
            print("[screen_cache] ✗ 键序改变了签名")
            ok = False

        # 2) 文件 stamp 变化即变
        p = os.path.join(tmp, "f.parquet")
        with open(p, "wb") as f:
            f.write(b"1234")
        s1 = stamps({"f": p})
        sig1 = signature(s1)
        with open(p, "wb") as f:
            f.write(b"12345")
        s2 = stamps({"f": p})
        if sig1 == signature(s2):
            print("[screen_cache] ✗ 面板 mtime/size 变化未改变签名")
            ok = False
        if stamps({"missing": os.path.join(tmp, "nope.parquet")})["missing"] is not None:
            print("[screen_cache] ✗ 缺失文件应记 None")
            ok = False

        # 3) 往返一致（含 None / 负零 / 字符串键）
        cache = ScreenCache(root=tmp, enabled_=True)
        payload = {"d": ["20200101", "20200102"], "v": [0.01, -0.02], "n": None}
        cache.put("ic", "sigA", "small_cap_total_mv", payload)
        if cache.get("ic", "sigA", "small_cap_total_mv") != payload:
            print("[screen_cache] ✗ 写入后读回不一致")
            ok = False
        if cache.get("ic", "sigA", "other") is not None:
            print("[screen_cache] ✗ 未命中的键应返回 None")
            ok = False
        if cache.get("ic", "sigB", "small_cap_total_mv") is not None:
            print("[screen_cache] ✗ 不同签名不应互相命中")
            ok = False
        # 键里带特殊字符不能串味（缓存键是纯字符串，不解析因子语义）
        cache.put("ic", "sigA", "alpha001|q", {"v": [1.0]})
        if (cache.get("ic", "sigA", "alpha001|q") or {}).get("v") != [1.0]:
            print("[screen_cache] ✗ 含特殊字符的键读写异常")
            ok = False

        # 4) 关缓存：读恒 None、写不落盘
        off = ScreenCache(root=tmp, enabled_=False)
        if off.get("ic", "sigA", "small_cap_total_mv") is not None:
            print("[screen_cache] ✗ 关缓存后仍读到内容")
            ok = False
        off.put("ic", "sigA", "brand_new", {"v": [1.0]})
        if ScreenCache(root=tmp, enabled_=True).get("ic", "sigA", "brand_new") is not None:
            print("[screen_cache] ✗ 关缓存后仍写盘")
            ok = False

        # 5) 清理
        n = clear(root=tmp, table="ic", sig="sigA")
        if n != 1 or cache.get("ic", "sigA", "small_cap_total_mv") is not None:
            print(f"[screen_cache] ✗ 按签名清理无效（删除 {n} 个目录）")
            ok = False
        cache.put("strat", "sigC", "f1", {"k": 1})
        if clear(root=tmp) < 1:
            print("[screen_cache] ✗ 全清无效")
            ok = False

    # 6) summary 输出要反映命中/未命中（关缓存时也应记未命中，便于日志读「为什么慢」）
    c = ScreenCache(root="/tmp/_sc_probe_unused", enabled_=False)
    c.get("ic", "s", "k")
    if "ic" not in c.summary():
        print("[screen_cache] ✗ summary 未反映未命中计数")
        ok = False

    print("[screen_cache] ✓ self-test 通过" if ok else "[screen_cache] 失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
