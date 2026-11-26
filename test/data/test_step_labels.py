# -*- coding: utf-8 -*-
"""链路步骤显示名契约（`data.refresh.STEP_LABELS` / `label_of`）。

用户 2026-11-15 口径：日志里必须是「**动词 + 名词**（key）」——`meta`/`rf`/`mv`
这类缩写单独出现没人看得懂；内部 key 一律保留（needs 裁剪、失败上报、timings 都按 key）。
"""
from data import refresh

#: 抓数链路的标准步骤（A 股 + 港美）
EXPECTED = (
    "meta", "rf", "mv", "pools", "kline", "ret", "bench_pools", "index",
    "fundamental", "capital_flow", "futures", "status", "wide_store", "verify",
    "stock_list", "kline_raw_hfq", "kline_adj", "us_shard_sync",
)

#: 显示名必须以动词开头（名词单独出现说明还是在报数据对象，不是报动作）
VERBS = ("抓取", "构建", "计算", "回算", "校验", "体检", "拉取", "归并")


def test_every_chain_step_is_labelled():
    for name in EXPECTED:
        assert name in refresh.STEP_LABELS, f"{name} 缺显示名"


def test_labels_start_with_verb_and_keep_key():
    for name in EXPECTED:
        label = refresh.label_of(name)
        assert label != name, f"{name} 没有显示名（会原样打印 key）"
        assert label.startswith(VERBS), f"{name} 的显示名不是动词开头：{label}"
        assert label.endswith(f"（{name}）"), f"{name} 的显示名必须带 key：{label}"


def test_unknown_step_returns_key():
    """未登记的步骤原样返回 key（不静默猜、不硬编一个假名字）。"""
    assert refresh.label_of("some_new_step") == "some_new_step"
    assert refresh.label_of("") == ""


def test_batch_and_suffix_steps_keep_full_key():
    """分批步骤（`kline#1/3`）与带参基准池（`bench_pools:smallFreeCapLiq`）归到 base key，括号留全名。"""
    assert refresh.label_of("kline#1/3") == "抓取日线行情（kline#1/3）"
    assert refresh.label_of("bench_pools:smallFreeCapLiq") == "构建自建基准池（bench_pools:smallFreeCapLiq）"


def test_universe_step_is_gone():
    """2026-11-15：`universe` 步骤随全市场名单下线，不应再有显示名。"""
    assert "universe" not in refresh.STEP_LABELS


if __name__ == "__main__":
    for fn in (test_every_chain_step_is_labelled, test_labels_start_with_verb_and_keep_key,
               test_unknown_step_returns_key, test_batch_and_suffix_steps_keep_full_key,
               test_universe_step_is_gone):
        fn()
    print("test_step_labels: 全通过")
