# -*- coding: utf-8 -*-
"""统一证券状态表（`data/store/securities.py`）自检 — **不联网、不写业务数据**（临时目录）。

覆盖用户 2026-11-10 的三条要求：
  1. 三市场（cn/us/hk）**同一套判据**：`skip_codes` 是唯一入口；
  2. **已知退市就不抓**：`status=DELISTED` 或 `delist_date < target` → 跳过；
  3. 判据的边界与降级：`delist_date == target` 仍要抓（当日可能还有行情）、
     表不存在/损坏/开关关闭 → **全部不跳**（优化件不得阻断抓数）。

跑法：`python test/data/test_security.py`
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data.store import securities as sec  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


class _TempTable:
    """把 `security.path_of` 临时指向临时目录（测试绝不碰 data/meta）。"""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="sec_status_")
        self._orig = sec.path_of

    def __enter__(self):
        sec.path_of = lambda market: os.path.join(self.dir, "%s.parquet" % market)
        return self

    def __exit__(self, *exc):
        sec.path_of = self._orig
        return False


def case_build_from_basicinfo():
    print("[1] 富途 basicinfo → 状态（delisting 布尔 + listing_date）")
    rows = [
        {"code": "US.INDV", "listing_date": "", "delisting": True},
        {"code": "US.MMED", "listing_date": "2026-03-06", "delisting": False},
        {"code": "US.AAPL", "listing_date": "1980-12-12", "delisting": False},
    ]
    st = sec.build_from_basicinfo(rows, market="us")
    _check("INDV 应为已退市", st["INDV"]["status"] == sec.STATUS_DELISTED, str(st["INDV"]))
    _check("MMED 应为在市（源脏数据≠退市）",
           st["MMED"]["status"] == sec.STATUS_LISTED, str(st["MMED"]))
    _check("listing_date 归一为 YYYYMMDD", st["MMED"]["list_date"] == "20260306",
           str(st["MMED"]["list_date"]))
    _check("富途不给退市日期 → 空串", st["INDV"]["delist_date"] == "", str(st["INDV"]))

    hk = sec.build_from_basicinfo([{"code": "HK.00700", "listing_date": "2004-06-16",
                                    "delisting": False}], market="hk")
    _check("港股前缀剥离", "00700" in hk, str(list(hk)))


def case_build_cn():
    print("[2] A 股 stock_list → 状态（delist_date / list_status）")
    sl = {
        "600000.SH": {"list_date": "19991110", "delist_date": "", "list_status": "L"},
        "600001.SH": {"list_date": "19980101", "delist_date": "20200101", "list_status": "D"},
        "600002.SH": {"list_date": "19980101", "delist_date": "", "list_status": "P"},
    }
    st = sec.build_cn(stock_list=sl)
    _check("在市", st["600000.SH"]["status"] == sec.STATUS_LISTED, str(st["600000.SH"]))
    _check("有退市日期 → 已退市",
           st["600001.SH"]["status"] == sec.STATUS_DELISTED, str(st["600001.SH"]))
    _check("暂停上市按在市（还可能复牌）",
           st["600002.SH"]["status"] == sec.STATUS_LISTED, str(st["600002.SH"]))


def case_is_delisted_boundary():
    print("[3] 判据边界：delist_date == target 仍要抓")
    _check("退市日早于 target → 跳过",
           sec.is_delisted({"status": 0, "delist_date": "20200101"}, "20261110"))
    _check("退市日 == target → 不跳（当日可能还有行情）",
           not sec.is_delisted({"status": 0, "delist_date": "20261110"}, "20261110"))
    _check("status=DELISTED 优先于日期（美股无日期也能判）",
           sec.is_delisted({"status": 1, "delist_date": ""}, "20261110"))
    _check("未知票 → 不跳", not sec.is_delisted({}, "20261110"))


def case_roundtrip_and_skip():
    print("[4] 落盘往返 + skip_codes 三分支")
    with _TempTable():
        _check("表不存在 → 全部不跳",
               sec.skip_codes("us", ["A", "B"], "20261110") == (["A", "B"], []))
        sec.save("us", {"A": {"status": sec.STATUS_DELISTED, "delist_date": ""},
                        "B": {"status": sec.STATUS_LISTED, "list_date": "20200101",
                              "delist_date": ""}}, source="test")
        st = sec.load("us")
        _check("往返：A 已退市", st["A"]["status"] == sec.STATUS_DELISTED, str(st.get("A")))
        _check("往返：B 在市", st["B"]["status"] == sec.STATUS_LISTED, str(st.get("B")))
        keep, skip = sec.skip_codes("us", ["A", "B", "C"], "20261110")
        _check("A 被跳过", skip == ["A"], str(skip))
        _check("B 与未知票 C 都保留", keep == ["B", "C"], str(keep))
        _check("describe 可读", "已退市 1" in sec.describe("us"), sec.describe("us"))
        _check("空状态拒绝落盘", _raises(ValueError, lambda: sec.save("us", {}, source="t")))


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    except Exception:                                   # noqa: BLE001
        return False
    return False


def case_enabled_switch():
    print("[5] 开关 / 降级：过滤是优化件，不得阻断抓数")
    orig = sec.enabled
    try:
        with _TempTable():
            sec.save("us", {"A": {"status": sec.STATUS_DELISTED, "delist_date": ""}},
                     source="test")
            sec.enabled = lambda: False
            _check("开关关闭 → 不跳", sec.skip_codes("us", ["A"], "20261110") == (["A"], []))
            sec.enabled = orig
            _check("开关打开 → 跳过", sec.skip_codes("us", ["A"], "20261110")[1] == ["A"])

            # 损坏的表文件：load 返回空 → 不跳
            with open(sec.path_of("us"), "wb") as f:
                f.write(b"not a parquet")
            _check("表损坏 → 全部不跳",
                   sec.skip_codes("us", ["A"], "20261110") == (["A"], []))
    finally:
        sec.enabled = orig


def main():
    case_build_from_basicinfo()
    case_build_cn()
    case_is_delisted_boundary()
    case_roundtrip_and_skip()
    case_enabled_switch()
    print("\n全部通过（test/data/test_security.py）")


if __name__ == "__main__":
    main()
