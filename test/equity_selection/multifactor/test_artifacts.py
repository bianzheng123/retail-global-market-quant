# -*- coding: utf-8 -*-
"""流水线产物路径契约自检（`src/equity_selection/multifactor/config/artifacts.py`）。

跑法：`python test/equity_selection/multifactor/test_artifacts.py`（`test/` 下不放 `__init__.py`）。

> 2026-11-02 从 `config/artifacts.py::_self_test` 整体迁移至此：`src/` 不再保留自检代码。
> `globals().update(vars(_M))` 把被检模块的模块级名字注入命名空间，断言函数体逐字复用。
"""
import importlib
import os
import re
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("equity_selection.multifactor.config.artifacts")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test() -> None:
    """校验：阶段名与 `stages.STEPS` 一致 / 步号覆盖且同一步可多产物 / 模式产物落对目录 / 未登记即报错。"""
    from equity_selection.multifactor.stages import STEPS

    steps = tuple(name for _, name, _ in STEPS)
    if tuple(STAGE_DIRS) != steps:
        raise SystemExit(
            f"[artifacts] STAGE_DIRS 的阶段名与 stages.STEPS 不一致：\n"
            f"  artifacts: {list(STAGE_DIRS)}\n  train    : {list(steps)}")
    if len(set(STAGE_DIRS.values())) != len(STAGE_DIRS):
        raise SystemExit("[artifacts] STAGE_DIRS 的目录名有重复")
    for stage in STAGE_DIRS:
        d = stage_dir("/r", stage)
        if d != os.path.join("/r", STAGE_DIRS[stage]):
            raise SystemExit(f"[artifacts] stage_dir 结果异常：{d}")
    # 物理名：编号规范 + 全局唯一 + 首段编号 == 阶段号
    numbered = re.compile(r"^(\d+)_(\d+)_.+\.[A-Za-z0-9]+$")
    seen: dict[str, str] = {}
    for name in ARTIFACT_FILE:
        fname = physical(name)
        m = numbered.match(fname)
        if not m:
            raise SystemExit(f"[artifacts] {name} 的物理名 {fname!r} 不带编号")
        if int(m.group(1)) != STAGE_NO[stage_of(name)]:
            raise SystemExit(
                f"[artifacts] {name} 物理名 {fname!r} 首段编号与阶段 {stage_of(name)} 不一致")
        if fname in seen:
            raise SystemExit(f"[artifacts] 物理名重复：{fname!r}（{seen[fname]} / {name}）")
        seen[fname] = name
    # 步号语义：第二段 = 该阶段第几步（不是第几份产物），故同一步可有多份产物共享编号
    for stage, steps in STAGE_STEPS.items():
        got = {step_of(n) for n in artifacts_of(stage)}
        if got != set(range(1, len(steps) + 1)):
            raise SystemExit(
                f"[artifacts] 阶段 {stage} 的步号覆盖不全：声明 {steps}，实际 {sorted(got)}")
    _ic_step1 = [n for n in artifacts_of("s3_single_filter") if step_of(n) == 1]
    if len(_ic_step1) < 3:
        raise SystemExit(
            f"[artifacts] s3 第 1 步应有多份产物（IC 汇总/序列/报告…），实际 {_ic_step1}")
    if not all(physical(n).startswith("3_1_") for n in _ic_step1):
        raise SystemExit(
            "[artifacts] s3 第 1 步产物的编号前缀应全为 3_1_："
            f"{[(n, physical(n)) for n in _ic_step1]}")
    if len({physical(n) for n in _ic_step1}) != len(_ic_step1):
        raise SystemExit("[artifacts] 同一步内多份产物的物理名必须互不相同")
    for name, stage in ARTIFACT_STAGE.items():
        want = os.path.join("/r", STAGE_DIRS[stage], physical(name))
        if path("/r", name) != want:
            raise SystemExit(f"[artifacts] {name} 的路径不符：{path('/r', name)}")
        if os.path.basename(path("/r", name)) != physical(name):
            raise SystemExit(f"[artifacts] {name} 的落盘名未用编号物理名")
    if composite_panel("/r", "erc_m36") != os.path.join(
            "/r", "s5_composite", "5_1_composite_erc_m36.parquet"):
        raise SystemExit("[artifacts] composite_panel 路径不符")
    if nav_bench("/r", "hs300") != os.path.join("/r", "s6_backtest", "6_1_nav_bench_hs300.csv"):
        raise SystemExit("[artifacts] nav_bench 路径不符")
    if wfo_dir("/r") != os.path.join("/r", "s6_backtest", "wfo"):
        raise SystemExit("[artifacts] wfo_dir 路径不符")
    try:
        path("/r", "no_such_artifact.csv")
    except SystemExit:
        pass
    else:
        raise SystemExit("[artifacts] 未登记产物名未报错（必须 fail-fast）")
    # 写路径必须建目录：用临时目录验一次真实行为
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = write_path(tmp, "composite_compare.csv")
        if not os.path.isdir(os.path.dirname(p)):
            raise SystemExit(f"[artifacts] write_path 没建目录：{p}")
        p2 = composite_panel(tmp, "equal", write=True)
        if not os.path.isdir(os.path.dirname(p2)):
            raise SystemExit(f"[artifacts] composite_panel(write=True) 没建目录：{p2}")
        if timing_screen(tmp, "lv1_zz2000", write=True) != os.path.join(
                tmp, "s6_backtest", "6_1_timing_screen_lv1_zz2000.csv"):
            raise SystemExit("[artifacts] timing_screen 路径不符")
    for stage in STAGE_DIRS:
        artifacts_of(stage)   # 未知阶段会报错，这里只是逐个走一遍
    print(f"[artifacts] self-test ok：{len(STAGE_DIRS)} 个阶段 / "
          f"{len(ARTIFACT_STAGE)} 个登记产物")


def main() -> int:
    _self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
