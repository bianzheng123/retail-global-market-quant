# -*- coding: utf-8 -*-
"""推理进度两条链的输出契约（`inference.progress.StageLogger`）。

守三件事：
  1. 推理链前缀固定 `[推理 k/4]`、抓数链前缀固定 `[抓数 i/n]`（两条链不能混）；
  2. `done` 必须带耗时、`fail` 只取原因首行（不把整段 traceback 糊进日志）；
  3. `progress=None` 时**零输出**（内核无打印契约，复现链路靠它保持逐位一致）。
"""
import io
import os
import sys
from contextlib import redirect_stdout

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# 本文件只测日志契约（`StageLogger` 的输出格式），不抓任何数据；
# `inference` 包导入期会装载编排守卫，盘中运行必须显式声明「本次不碰当日 bar」。
os.environ.setdefault("QUANT_ALLOW_INTRADAY_FETCH", "1")

from inference.progress import STAGES, StageLogger  # noqa: E402


def _logger():
    lines = []
    return lines, StageLogger(emit=lines.append, total=4)


def test_stage_names_are_verb_plus_noun():
    assert STAGES == {1: "构建基础板块池", 2: "抓取数据", 3: "计算因子", 4: "计算候选股"}
    for name in STAGES.values():
        assert name[:2] in ("构建", "抓取", "计算", "回算", "校验", "体检", "拉取", "归并")


def test_start_done_lines():
    lines, lg = _logger()
    lg.start(1, "cn_main∪cn_gem")
    lg.done(1)
    assert lines[0] == "[推理 1/4] 构建基础板块池（cn_main∪cn_gem） …"
    assert lines[1].startswith("[推理 1/4] 构建基础板块池（cn_main∪cn_gem） … 完成 ")
    assert lines[1].endswith("s")


def test_step_lines_use_capture_prefix():
    lines, lg = _logger()
    lg.start(2, "9 步")
    lg.step(3, 9, "抓取估值（mv）")
    lg.done(2)
    assert lines[1] == "  [抓数 3/9] 抓取估值（mv）"
    assert lines[2].startswith("[推理 2/4] 抓取数据（9 步） … 完成 ")


def test_fail_keeps_first_line_only():
    lines, lg = _logger()
    lg.start(4, "池内筛选 → 打分 → 取前 N")
    lg.fail(4, "boom: 池为空\n第二行不该出现")
    assert lines[1] == ("[推理 4/4] 计算候选股（池内筛选 → 打分 → 取前 N） … "
                        "✗ boom: 池为空")


def test_skip_and_start_order_independent():
    lines, lg = _logger()
    lg.skip(1, "--no-fetch")
    lg.skip(2, "--no-fetch")
    assert lines == ["[推理 1/4] 构建基础板块池 … 跳过（--no-fetch）",
                     "[推理 2/4] 抓取数据 … 跳过（--no-fetch）"]


def test_run_steps_without_on_step_is_silent():
    """`on_step=None`（数据层默认）= 不回调、不打印。"""
    from data import refresh

    buf = io.StringIO()
    with redirect_stdout(buf):
        out = refresh.run_steps([], on_step=None)
    assert out["steps"] == 0
    assert buf.getvalue() == ""


def test_run_steps_calls_on_step():
    """给了 `on_step` 时按「执行前」回调，序号 1..n 连续。"""
    from data import refresh

    calls = []

    steps = [refresh.Step("cn", f"s{i}", "json:dumps", {"obj": []}) for i in (1, 2)]
    refresh.run_steps(steps, lazy_weekly=False, on_step=lambda i, n, s: calls.append((i, n, s.name)))
    assert calls == [(1, 2, "s1"), (2, 2, "s2")]


if __name__ == "__main__":
    for fn in (test_stage_names_are_verb_plus_noun, test_start_done_lines,
               test_step_lines_use_capture_prefix, test_fail_keeps_first_line_only,
               test_skip_and_start_order_independent, test_run_steps_without_on_step_is_silent,
               test_run_steps_calls_on_step):
        fn()
    print("test_progress: 全通过")
