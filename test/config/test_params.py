# -*- coding: utf-8 -*-
"""自检：根 `config/` 装载器与**唯一门槛表**（`src/common/util/params.py` + `strategy_config.FREQ_CRITERIA`）。

为什么单列：阈值真身在 2026-11-03 从 Python 常量迁到 YAML，最容易踩的坑是
「带 `extends` 的体检档第二次读取时继承链断掉」（缓存对象被原地 `pop`），
以及「四档被删成三档但没人发现」。这两类问题都不会在语法/导入检查里暴露。

覆盖：
  1. 正式档：四档齐全、每档 7 键（**无 `min_periods`**，该键已改为 `ceil((crit_ref/icir_abs)²)`
     自动推导）、`HORIZONS=(1,5,20)`、`FREQ_TO_PREDICT_DAYS` 映射正确；
  2. 按阶段 / 步骤的阈值视图：每步视图含本步键、不含别人的键（2026-11-03 重构）；
  3. 结构契约：旧顶层键报错、步骤块多一个键（拼错）也报错；
  4. 运行档（子进程 `QUANT_CONFIG_PROFILE=dev`）：**不放宽任何门槛**——四档 / 公共项 /
     分层 / 共线 / 训练常量 / 单折复核与正式档逐字段相同；`train.dev.yaml` 必须不存在，
     `params.load` 不得再有 `profiled=` 参数（2026-11-13 删除分档机制）；
  5. 阈值不可实验级覆盖：train.yaml 里写 `single_filter.criteria` 直接 `SystemExit`；
  6. 缺文件 / 未知档位 → `SystemExit`（不静默回落）。

运行：`python test/config/test_params.py`（也由 `test/run_all.py` 递归收集）。
"""
from __future__ import annotations

import math
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(_HERE))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util import params  # noqa: E402
from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402


def _fail(msg):
    print(f"✗ {msg}")
    raise SystemExit(1)


def check_standard():
    """正式档：四档齐全 + 每档 6 键 + 显著性是二分块 + 档位映射 + 派生期数自洽。"""
    assert set(sc.FREQ_CRITERIA) == {"daily", "weekly", "monthly", "quarterly"}, \
        f"四档不齐：{sorted(sc.FREQ_CRITERIA)}"
    for f, tier in sc.FREQ_CRITERIA.items():
        if set(tier) != set(sc.FREQ_TIER_KEYS):
            _fail(f"{f} 档键集不齐：{sorted(tier)}")
        # 2026-11-07：`min_seg_periods` 已移出 by_freq（→ step2_stability.regime），此处不再断言
        for k in ("ic_spearman_abs", "ic_pearson_abs", "icir_abs",
                  "pos_min", "predict_days"):
            if not isinstance(tier[k], (int, float)) or isinstance(tier[k], bool):
                _fail(f"{f}.{k} 不是数值：{tier[k]!r}")
        # 2026-11-18：`nw_t_abs` 已删除；显著性判据提到 step1_ic.t_alpha 二分块，档内不许再写
        if "nw_t_abs" in tier:
            _fail(f"{f} 档仍有 nw_t_abs 键（已删除，判据见 step1_ic.t_alpha）")
        if "t_alpha" in tier:
            _fail(f"{f} 档仍有 t_alpha 键（2026-11-18 已提到 step1_ic.t_alpha 二分块）")
        # 期数下限不再配置（2026-11-03）：必须由 icir_abs / t_alpha 自动推导
        if "min_periods" in tier:
            _fail(f"{f} 档不该再有 min_periods 键（已改为自动推导）")
        mp = sc.min_periods_of(f)
        crit_ref = sc.crit_ref()
        if mp != int(math.ceil((crit_ref / tier["icir_abs"]) ** 2)):
            _fail(f"{f} 档派生期数 {mp} ≠ ceil((crit_ref/icir_abs)²)")
        # 自洽（由推导式保证，留作回归护栏）：ICIR·√min_periods ≥ 正态近似临界值
        if tier["icir_abs"] * mp ** 0.5 < crit_ref - 1e-9:
            _fail(f"{f} 档阈值自相矛盾（icir·√min_periods < crit_ref）")
        # 小样本分档块必须装载齐全（缺键会在 ic_engine.significance_test 处才炸，这里提前拦）
        if set(sc.SMALL_SAMPLE) != set(sc.SMALL_SAMPLE_KEYS):
            _fail(f"SMALL_SAMPLE 键集异常：{sorted(sc.SMALL_SAMPLE)}")
        if int(sc.SMALL_SAMPLE["n_cut"]) < 8 or int(sc.SMALL_SAMPLE["min_n"]) < 4:
            _fail(f"SMALL_SAMPLE 越界：{sc.SMALL_SAMPLE}")
        if "nw_max_lag" in tier:
            _fail(f"{f} 档不该再有 nw_max_lag 键（2026-11-16 已改为按书式 2.65 自动）")
    # 显著性判据的二分块：键集恰好两键，且 large_n 是临界值、small_n 是名义水平（单位不同）
    if set(sc.T_ALPHA) != set(sc.T_ALPHA_KEYS):
        _fail(f"T_ALPHA 键集异常：{sorted(sc.T_ALPHA)}")
    if float(sc.T_ALPHA["large_n"]) <= 0:
        _fail(f"T_ALPHA.large_n={sc.T_ALPHA['large_n']} 必须是正的 t 临界值")
    if not (0.0 < float(sc.T_ALPHA["small_n"]) < 1.0):
        _fail(f"T_ALPHA.small_n={sc.T_ALPHA['small_n']} 必须是 (0,1) 的名义水平")
    if abs(sc.crit_ref() - float(sc.T_ALPHA["large_n"])) > 1e-12:
        _fail("crit_ref() 必须等于 T_ALPHA.large_n（派生期数与判定用同一个临界值）")
    # 择时侧独立声明了同键集常量（零依赖约束），两域同源由这里守
    try:
        from timings.config import params as _tp
        if tuple(_tp.IC_T_ALPHA_KEYS) != tuple(sc.T_ALPHA_KEYS):
            _fail(f"择时侧 IC_T_ALPHA_KEYS={_tp.IC_T_ALPHA_KEYS} 与选股侧 "
                  f"{sc.T_ALPHA_KEYS} 不一致")
    except Exception as exc:                      # 择时包缺失不阻塞本用例
        print(f"  （跳过择时侧一致性检查：{exc}）")
    if sc.PREDICT_DAYS != (1, 5, 20):
        _fail(f"HORIZONS 应为 (1,5,20)，实际 {sc.PREDICT_DAYS}")
    if sc.FREQ_TO_PREDICT_DAYS != {"daily": 1, "weekly": 5, "monthly": 20, "quarterly": 60}:
        _fail(f"FREQ_TO_PREDICT_DAYS 异常：{sc.FREQ_TO_PREDICT_DAYS}")
    if sc.MODE_TO_PREDICT_DAYS["biweekly"] != 5:
        _fail(f"biweekly 应落到 weekly(5)，实际 {sc.MODE_TO_PREDICT_DAYS['biweekly']}")
    # 评估档 h=5 与 weekly 频率档必须同源（同一套标准的直接体现）
    if sc.ic_criteria("weekly")["ic_spearman_abs"] != sc.FREQ_CRITERIA["weekly"]["ic_spearman_abs"]:
        _fail("weekly 档的第 1 步视图与 FREQ_CRITERIA 不一致")
    # 按步视图必须各就各位（2026-11-03 重构：不存在「什么都有」的大字典）
    if "min_n" not in sc.ic_criteria("daily"):
        _fail("第 1 步视图缺 common.min_n")
    if "roll_window" not in sc.stability_criteria("daily"):
        _fail("第 2 步视图缺 roll_window")
    if "judge_periods" not in sc.stratify_criteria(sc.DEFAULT_FREQ):
        _fail("第 3 步视图缺 n_groups")
    if "corr_threshold" not in sc.factor_value_corr_criteria():
        _fail("s4 第 1 步视图缺 corr_threshold")
    if "seed_corr_threshold" in sc.factor_value_corr_criteria():
        _fail("s4 第 1 步视图不应再有 seed_corr_threshold（2026-11-07 合并为单一阈值）")
    if "ic_corr_threshold" not in sc.ic_corr_criteria():
        _fail("s4 第 2 步视图缺 ic_corr_threshold")
    if "min_overlap_periods" not in sc.ic_corr_criteria():
        _fail("s4 第 2 步视图缺 min_overlap_periods（期数口径，不是股票只数）")
    if "window_days" in sc.ic_corr_criteria():
        _fail("s4 第 2 步视图不应含 window_days（IC 序列用整个训练段，不截窗口）")
    if "corr_threshold" in sc.collinearity_criteria():
        _fail("s4 第 3 步视图不应含 corr_threshold（相关判定已归第 1/2 步）")
    if "vif_threshold" not in sc.collinearity_criteria():
        _fail("s4 第 3 步视图缺 vif_threshold")
    if "min_resid_ratio" not in sc.fama_macbeth_criteria("daily"):
        _fail("s4 第 4 步视图缺 min_resid_ratio")
    if "min_inc_t" not in sc.fama_macbeth_criteria("daily"):
        _fail("s4 第 4 步视图缺 min_inc_t（FMB 系数 |NW-t| 门槛）")
    if hasattr(sc, "confirm_criteria"):
        _fail("原 s4 第 4 步（单折 holdout）已删除（2026-11-16），不应再有 confirm_criteria()")
    # 跨步不串味：第 1 步视图不得含稳定性/分层/共线的键
    for leaked in ("roll_window", "n_groups", "vif_threshold"):
        if leaked in sc.ic_criteria("daily"):
            _fail(f"第 1 步视图混入了别人的阈值 {leaked}")


def _load_with_criteria(text: str):
    """在临时 config 目录里用**给定的 train.yaml 内容**装载 strategy_config（抛错即返回 stderr）。"""
    import shutil
    import tempfile
    code = ("import sys\n"
            "sys.path.insert(0, %r)\n"
            "from equity_selection.multifactor.config import strategy_config\n") % _SRC
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "config")
        shutil.copytree(params.config_root(), root)
        target = os.path.join(root, "equity_selection", "multifactor", "train.yaml")
        # 2026-11-13 起只有一份 train.yaml（`train.dev.yaml` 已删除），不必再覆盖第二份
        with open(target, "w", encoding="utf-8") as f:
            f.write(text)
        env = dict(os.environ, QUANT_CONFIG_DIR=root)
        env.pop(params.PROFILE_ENV, None)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    return r


def check_obsolete_and_exact_keys():
    """结构契约：旧顶层键报错、步骤块**多一个键**也报错（拼错的键不能静默不生效）。"""
    with open(os.path.join(params.config_root(), "equity_selection", "multifactor", "train.yaml"),
              encoding="utf-8") as f:
        real = f.read()

    bad_top = real + "\nsingle_filter:\n  common: {min_n: 30}\n"
    r = _load_with_criteria(bad_top)
    if r.returncode == 0:
        _fail("旧顶层键 single_filter 未被拒绝（会造出两套写法）")
    if "single_filter" not in (r.stdout + r.stderr):
        _fail(f"旧顶层键的报错没指出键名：{r.stdout[-300:]}{r.stderr[-300:]}")

    _lines = real.splitlines(keepends=True)
    _idx = next((i for i, ln in enumerate(_lines) if ln.strip().startswith("bull_up:")), None)
    if _idx is None:
        _fail("自检构造失败：train.yaml 里找不到 `bull_up:`（改了这一行请同步本用例）")
    _lines.insert(_idx + 1, "    rol_window: 244\n")       # 故意拼错 roll_window
    bad_step = "".join(_lines)
    r = _load_with_criteria(bad_step)
    if r.returncode == 0:
        _fail("步骤块出现拼错的键（rol_window）未被拒绝")
    if "rol_window" not in (r.stdout + r.stderr):
        _fail(f"拼错键的报错没指出键名：{r.stdout[-300:]}{r.stderr[-300:]}")

    # 2026-11-07：第 5 阶段合成参数归并到 s5_composite 父块，两个旧顶层键必须报错**并指出新路径**
    for legacy, want in (("weight_schema_params", "s5_composite.weight_schema_params"),
                         ("experience", "s5_composite.experience")):
        r = _load_with_criteria(real + f"\n{legacy}:\n  dummy: 1\n")
        msg = r.stdout + r.stderr
        if r.returncode == 0:
            _fail(f"旧顶层键 {legacy} 未被拒绝（会造出两套真身）")
        if legacy not in msg or want not in msg:
            _fail(f"旧顶层键 {legacy} 的报错没同时指出旧键名与新路径 {want}：{msg[-300:]}")


def check_dev_profile():
    """`QUANT_CONFIG_PROFILE=dev` **不再放宽任何门槛**（2026-11-13 用户决议）。

    背景：`train.dev.yaml` 曾只覆盖季频档的 t 门槛（临界值 1.65 → 1.2，派生期数 69 → 36），
    目的是让 6 年小样本下的季频因子不至于必然全灭。它带来的成本（多一份阈值文件、
    多一条 `extends` 继承链、`config/README` 与阈值速查表各多一行、以及「到底哪份表生效」
    的疑问）高于收益——L2 本来就只验链路、不出结论。该文件已删除。

    本用例守的是**删除后的一致性**：
      1. `QUANT_CONFIG_PROFILE=dev` 时四档阈值 / 公共项 / 分层 / 共线 / 训练常量 /
         单折复核配置与正式档**逐字段相同**（不存在第二条阈值路径）；
      2. `is_dev_profile()` 仍为 True（告警降级语义还在，它不读任何 yaml）；
      3. `config/equity_selection/multifactor/train.dev.yaml` **不存在**（删干净，别复活）；
      4. `params.load` 不再接受 `profiled=` 参数（防止有人把分档机制又接回来）。
    """
    code = (
        "import sys, json; sys.path.insert(0, %r)\n"
        "from equity_selection.multifactor.config import strategy_config as sc\n"
        "print(json.dumps({'tiers': sc.FREQ_CRITERIA,\n"
        "                  'incr': sc.fama_macbeth_criteria(sc.DEFAULT_FREQ),\n"
        "                  'common': sc.COMMON_CRITERIA,\n"
        "                  'strat': sc.stratify_criteria(sc.DEFAULT_FREQ),\n"
        "                  'value_corr': sc.factor_value_corr_criteria(),\n"
        "                  'ic_corr': sc.ic_corr_criteria(),\n"
        "                  'collin': sc.collinearity_criteria(),\n"
        "                  'missing': sc.MISSING_MODE,\n"
        "                  'wsp': sc.WEIGHT_SCHEMA_PARAMS,\n"
        "                  'exp': sc.EXPERIENCE,\n"
        "                  'dev': sc.is_dev_profile()}))\n") % _SRC
    env = dict(os.environ, QUANT_CONFIG_PROFILE="dev")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        _fail(f"dev 档加载失败：{r.stderr.strip().splitlines()[-1:]}")
    import json
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if not out["dev"]:
        _fail("QUANT_CONFIG_PROFILE=dev 时 is_dev_profile() 应为 True")
    if set(out["tiers"]) != {"daily", "weekly", "monthly", "quarterly"}:
        _fail(f"四档不齐（档位 {sorted(out['tiers'])}）")

    # 1) 四档逐字段相同（含 quarterly：dev 档不再有放宽入口）
    for f in ("daily", "weekly", "monthly", "quarterly"):
        if out["tiers"][f] != sc.FREQ_CRITERIA[f]:
            _fail(f"dev 档 {f} 档与正式档不同（不得放宽任何门槛）："
                  f"{out['tiers'][f]} vs {sc.FREQ_CRITERIA[f]}")

    # 2) 共线 / VIF / 分层 / 公共项 / 训练常量 / 单折复核：逐字段相同
    if out["common"] != sc.COMMON_CRITERIA:
        _fail(f"dev 档 common 与正式档不一致：{out['common']}")
    _std_strat = sc.stratify_criteria(sc.DEFAULT_FREQ)
    # 子进程经 JSON 往返后 tuple → list，比较前统一形态
    _std_strat["judge_periods"] = list(_std_strat["judge_periods"])
    if out["strat"] != _std_strat:
        _fail(f"dev 档 step3_stratify 与正式档不一致：{out['strat']}")
    if out["value_corr"] != sc.factor_value_corr_criteria():
        _fail(f"dev 档 step1_factor_value_corr 与正式档不一致：{out['value_corr']}")
    if out["ic_corr"] != sc.ic_corr_criteria():
        _fail(f"dev 档 step2_ic_corr 与正式档不一致：{out['ic_corr']}")
    if out["collin"] != sc.collinearity_criteria():
        _fail(f"dev 档 step3_collinearity 与正式档不一致：{out['collin']}")
    if out["incr"] != sc.fama_macbeth_criteria(sc.DEFAULT_FREQ):
        _fail(f"dev 档 step4_fama_macbeth 与正式档不一致：{out['incr']}")
    for name, mine, std in (("missing_mode", out["missing"], sc.MISSING_MODE),
                            ("weight_schema_params", out["wsp"], sc.WEIGHT_SCHEMA_PARAMS),
                            ("experience", out["exp"], sc.EXPERIENCE)):
        if mine != std:
            _fail(f"dev 档训练常量 {name} 与正式档不一致：{mine} vs {std}")

    # 3) `.dev` 文件必须已删除（删干净，别复活）
    dev_file = os.path.join(params.config_root(), "equity_selection", "multifactor",
                            "train.dev.yaml")
    if os.path.exists(dev_file):
        _fail(f"体检档文件应已删除，实际仍存在：{dev_file}")

    # 4) 装载器不再支持分档参数（`load(..., profiled=)` 已下线）
    import inspect
    if "profiled" in inspect.signature(params.load).parameters:
        _fail("params.load 仍有 `profiled` 参数（分档机制不得复活）")


def check_predict_table():
    """线上侧参数表：`live_ic.yaml` 可装载，`live_ic` 五键齐全且 windows 是列表。"""
    cfg = params.live_ic()
    live = cfg.get("live_ic")
    if not isinstance(live, dict):
        _fail("live_ic.yaml 缺 live_ic 块（线上 IC 监控参数）")
    want = {"windows", "min_periods", "min_n", "pct_threshold", "neg_streak"}
    if set(live) != want:
        _fail(f"live_ic 键集不齐：{sorted(live)}（应为 {sorted(want)}）")
    if list(live["windows"]) != [60, 120]:
        _fail(f"live_ic.windows 异常：{live['windows']}")
    for legacy in ("equity_selection/multifactor/criteria.yaml",
                   "equity_selection/multifactor/criteria.dev.yaml",
                   "equity_selection/multifactor/params.yaml"):
        from common.error.errors import ConfigError
        try:
            params.load(legacy)
        except (SystemExit, ConfigError):   # 装载器已改抛 ConfigError（非 SystemExit）
            pass
        else:
            _fail(f"已删除的 {legacy} 仍能装载（硬切未生效）")


def check_no_experiment_override():
    """阈值不接受实验级覆盖：train.yaml 里写 criteria 即报错。"""
    from equity_selection.multifactor.config import adapter as ps
    try:
        ps._validate_single_filter({"single_filter": {"criteria": {"ic_spearman_abs": 0.02}}}, "x.yaml")
    except SystemExit:
        pass
    else:
        _fail("single_filter.criteria 未被拒绝（实验不该能改阈值）")
    try:
        ps._validate_group_filter({"group_filter": {"confirm": {"mode": "wfo"}}}, "x.yaml")
    except SystemExit:
        pass
    else:
        _fail("group_filter.confirm 未被拒绝")


def check_missing_and_bad_profile():
    """缺文件 / 未知档位必须报错，不静默回落。"""
    from common.error.errors import ConfigError
    try:
        params.load("no/such/file.yaml")
    except (SystemExit, ConfigError):      # 装载器已改抛 ConfigError（非 SystemExit）
        pass
    else:
        _fail("缺文件未报错")
    os.environ["QUANT_CONFIG_PROFILE"] = "no_such_profile"
    try:
        params.profile()
    except (SystemExit, ConfigError):
        pass
    else:
        _fail("未知 QUANT_CONFIG_PROFILE 未报错")
    finally:
        os.environ.pop("QUANT_CONFIG_PROFILE", None)


def main():
    check_standard()
    check_dev_profile()
    check_no_experiment_override()
    check_obsolete_and_exact_keys()
    check_predict_table()
    check_missing_and_bad_profile()
    print("✓ config 装载器与唯一门槛表自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
