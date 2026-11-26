# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md（§1.3~§1.7 执行链路 + `train.yaml` 字段表）

**train.yaml 模板同步校验**：`experiment/keep/train_template/equity_selection/<method>.yaml`
（字段字典，2026-11-12 起为文件夹形态，三份按 `method` 拆分）⟷ `src/` 里真正
消费 YAML 的代码，双向核对。

为什么需要它：`train.yaml` 的字段散落在 6 个模块的 `*_cfg.get("...")` 调用里，没有 schema 文件。
新增一个字段却忘了写进模板，模板就会慢慢变成「过期文档」；反过来模板里留着代码已删的字段，
读的人会照着写无效配置。本脚本把这两类漂移都变成 smoke 红灯。

八类检查：
  1. 代码有、模板无 → 报错「新增字段 X 未进模板」（模板漏文档）
  2. 模板有、代码无 → 报错「字段 X 代码已不读」（模板过期）
     ⚠️ 2026-11-16：块内字段改为**声明式装载**（`parse_config_blocks` 按
     `TRAIN_BLOCK_SPECS` 的 dataclass 解析、块内未知键判死），所以「契约里声明过」
     等价于「代码读了」（`_declared_names()`）；只认 `*.get("k")` 会把整块字段误报成死字段。
  3. 叶子键缺注释 → 报错（模板的使命是「解释每个字段」）
  4. 可调性标签错配 → 报错（`【可调参】/【集合】/【不可调参】` 必须与 grid_spec.kind 一致，
     每个字段的注释顺序固定：说明 → 可调性 → 取值）
  5. 枚举字段的「取值」行与代码常量不一致 → 报错（SCHEMES/MODES/RANK_KEYS/COST_OPTIONS/
     SIGNAL_REGISTRY 等改了却忘记改模板）
  6. **具名契约错配（2026-11-03）** → 报错：`equity_selection/config/config_contract.py` 的 8 块 dataclass
     （`TRAIN_BLOCK_SPECS`）与 `grid_spec` 注册表逐字段双向对齐、子块叶级键与
     `FILTER_KEYS` / 三张阈值表一致；预处理逐因子表见 `config/factor_library`；
     `strategy_schema.StrategySpec` 及子块与 `*_KEYS` 常量一致。
  7. **文件夹形态（2026-11-12）** → 报错：文件名必须 ∈ `strategy_method.METHODS` 且三种方法齐全、
     文件内 `method` 必须等于文件名、`para` 键集必须恰好等于 `METHOD_PARA_KEYS[method]`、
     三份的公共块（剔除 `para` 与 `strategy_timings`）必须逐字一致。
  8. **三份可解析** → 每份分别走各自策略线的 loader（多因子 / 财报 / index+hooks），
     `SystemExit` 转校验问题（静态字段对、结构不完整也能抓到）。
另外对**动态键**做运行时反射：`single_filter.criteria` 必须列全 `strategy_config.CRITERIA` /
`REGIME_PARAMS` / `MICROCAP_CRITERIA`；`strategy_timings.items` 每档的 `params` 必须与该信号的构造签名一致（信号来自 `SIGNAL_REGISTRY`）。

用法：
  python scripts/check_train_template.py            # 检查（有问题 exit 1）
  python scripts/check_train_template.py --verbose  # 额外打印各块字段数与模板文件清单
  python scripts/check_train_template.py --self-test # 自检校验器自身逻辑（毫秒级）
  python scripts/check_train_template.py --print-schema [train|strategy|all]
                                                       # 打印模板清单 + 两份契约的完整字段表（Markdown）

纯静态 + 只读：不读 `data/`、不 import 业务计算，只 import 常量表与信号注册表。
"""
import argparse
import ast
import copy
import os
import re
import sys
from dataclasses import fields as dc_fields
from typing import Annotated, get_args, get_origin, get_type_hints

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# 解释器版本守卫（2026-11-07）：**必须早于下面所有 `equity_selection.multifactor` 导入**——
# 那些模块里的 `equity_selection/config/config_contract.py` 用了 PEP 695（`type Grid[T] = ...`，仅 3.12+ 可解析），
# 在 3.10 下 import 期就抛 SyntaxError，届时再报「用错解释器」已经来不及。
if sys.version_info < (3, 12):
    print("✗ 解释器版本过低：当前 Python %d.%d.%d，本项目要求 >=3.12"
          "（pyproject.toml::requires-python；equity_selection/config/config_contract.py 用了 PEP 695）。"
          % sys.version_info[:3], file=sys.stderr)
    print("  改用：.venv/bin/python scripts/check_train_template.py"
          "   或   uv run python scripts/check_train_template.py", file=sys.stderr)
    raise SystemExit(2)

# 阈值真身 = 根 config/（2026-11-03）；本脚本同时校验它，缺文件/写错立即红
from common.util import params as _params  # noqa: E402

import yaml  # noqa: E402

from data.contract import board as board_mod  # noqa: E402
from equity_candidates import resolve as pools_mod  # noqa: E402
from benchmark import benchmark_choices, timing_bench_choices  # noqa: E402
from validation.backtest.cost import COST_OPTIONS  # noqa: E402
from validation.backtest.backtest_spec import EMPTY_TARGET_CHOICES  # noqa: E402
from validation.tuning.rank_rule import RANK_KEYS  # noqa: E402
from equity_selection.config import grid_spec  # noqa: E402
from equity_selection.config import config_contract as spec_mod  # noqa: E402
from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402
from equity_selection.multifactor.config import strategy_schema as ss  # noqa: E402
from timings.registry import SIGNAL_REGISTRY  # noqa: E402
from common.util.strategy_method import METHODS, METHOD_PARA_KEYS  # noqa: E402

# 模板改为**文件夹形态**（2026-11-12）：公共块 + 方法专属段合在一份，按 method 拆成三个文件。
#   experiment/keep/train_template/equity_selection/<method>.yaml
# 文件名 == method 值 == `strategy_method.METHODS` 之一；三份各自是完整可跑配置，
# 公共块（name/out、stock_candidates、策略公共字段、backtest、validation、report）必须逐字一致。
TEMPLATE_ROOT = os.path.join(_WS, "experiment", "keep", "train_template")
TEMPLATE_SUBDIR = "equity_selection"
TEMPLATE_DIR = os.path.join(TEMPLATE_ROOT, TEMPLATE_SUBDIR)

# 顶层合法键（= adapter.load_train_spec 会读的块 + name/out）
TOP_KEYS = {"name", "out", "stock_candidates", "strategy_equity_selection",
            "strategy_timings", "backtest", "validation", "report"}

# 择时信号的**运行期注入参数**：不是 YAML 字段（`timing_study` 逐折把训练窗学到的权重注入
# `CompositeTiming(weights=...)`），因此模板不允许也不能写它们。
EXCLUDE_PARAMS = {"weights"}

#: 互斥参数组：`signal → [(a, b), …]`。组内**恰好写一个**（模板必须给出完整示例，所以不能都不写；
#: 也不能都写——语义互斥）。目前只有 composite 的「手写因子清单 vs 训练窗七步筛选因子池」。
MUTEX_PARAMS = {"composite": (("factors", "screen"),)}

# 变量名 -> 块路径。键是 (相对路径, 可选函数名, 变量名)；函数名为 None 表示该文件内全局生效。
# 说明：同一个变量名 `cfg` 在不同函数里指不同块（adapter 指顶层、`factors/panels/panel_builder.py` 指
# factors 块），所以必须按「文件 + 函数」定位，不能只看变量名。
VAR_BLOCKS = {
    # 2026-11-11：`stock_candidates` 的字段解析统一到 `equity_candidates`（两条策略线共用），
    # `parse_pool_spec` 只剩「默认池注入 + 转 PoolSpec」，字段读取点在下面这个文件里。
    ("src/equity_candidates/parse/candidate_fields.py", "parse_spec", "cfg"): "stock_candidates",
    ("src/equity_candidates/parse/candidate_fields.py", "_reject_unknown", "cfg"): "stock_candidates",
    # 2026-11-11：块拆分与校验从 `load_train_spec` 抽到 `parse_config_blocks`
    # （训练配置与 predict.yaml 共用同一份），顶层块读取点跟着搬。
    ("src/equity_selection/config/train_loader.py", "parse_config_blocks", "cfg"): "@top",
    # `name` / `out` 只在 load_train_spec / normalize_config 里读（拆块后仍留在那里）
    ("src/equity_selection/config/train_loader.py", "load_train_spec", "cfg"): "@top",
    ("src/equity_selection/config/train_loader.py", "normalize_config", "cfg"): "@top",
    # 编排层：`stages.py` 的 7 个步骤函数直接读块对象
    # （`inputs.spec.report` / `strategy_equity_selection.para.single_filter.predict_days`），块级读取点按
    # 「文件 + 函数 + 变量名」登记。
    # `.get` 与属性两种读法都算（属性名必须是该块 dataclass 的声明字段，避免把 `.shape` 当键）。
    ("src/equity_selection/multifactor/stages.py", "step7_report", "report_cfg"): "report",
    ("src/equity_selection/multifactor/stages.py", None, "stock_candidates"): "stock_candidates",
    ("src/equity_selection/multifactor/stages.py", None, "preprocess"): "strategy_equity_selection.para.preprocess",
    ("src/equity_selection/multifactor/stages.py", None, "single_filter"): "strategy_equity_selection.para.single_filter",
    ("src/equity_selection/multifactor/stages.py", None, "group_filter"): "strategy_equity_selection.para.group_filter",
    ("src/equity_selection/multifactor/stages.py", None, "composite"): "strategy_equity_selection.para.composite",
    ("src/equity_selection/multifactor/stages.py", None, "backtest"): "backtest",
    ("src/equity_selection/multifactor/stages.py", None, "strategy"): "strategy_equity_selection",
    ("src/equity_selection/multifactor/stages.py", None, "report_cfg"): "report",
    ("src/equity_selection/multifactor/stages.py", None, "report"): "report",
    # s3 单因子筛查（原 s3_single_filter/screening.py）
    ("src/equity_selection/multifactor/s3_single_filter/screening.py", None, "single_filter_cfg"): "strategy_equity_selection.para.single_filter",
    ("src/equity_selection/multifactor/s3_single_filter/freq_grid.py", None, "filter_cfg"): ("strategy_equity_selection.para.single_filter", "strategy_equity_selection.para.group_filter"),
    # s4 多因子筛查（原 s3_single_filter/screening.py 第 4 步 + s3_single_filter/converge.py）
    ("src/equity_selection/multifactor/s4_group_filter/group_filtering.py", None, "filter_cfg"): ("strategy_equity_selection.para.single_filter", "strategy_equity_selection.para.group_filter"),
    ("src/equity_selection/multifactor/s4_group_filter/converge.py", None, "filter_cfg"): ("strategy_equity_selection.para.single_filter", "strategy_equity_selection.para.group_filter"),
    # s7 回测（原 s6_backtest/）
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", None, "backtest_cfg"): "backtest",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", None, "vcfg"): "validation",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", "resolve_fold_spec", "split"): "validation.split",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", "run_backtest", "split"): "validation.split",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", None, "split_cfg"): "validation.split",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", "resolve_fold_spec", "vcfg"): "validation",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", None, "stop_loss_cfg"): "strategy_equity_selection.stop_loss",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", None, "select_cfg"): "strategy_equity_selection.select",
    ("src/equity_selection/multifactor/s6_backtest/run_backtest.py", None, "strategy_cfg"): "strategy_equity_selection",
    # s6 择时（原 s6_backtest/ 的择时档读取）。2026-11-04 原语上提到中立层
    # 择时档位原语真身 `src/timings/s5_composite/variants.py`，扫描目标跟过去；
    # `timing_cfg` = timing_params 的入参，`tcfg` = expand_timings 的循环变量（读 enabled）
    ("src/timings/s5_composite/variants.py", None, "timing_cfg"): "strategy_timings.items",
    ("src/timings/s5_composite/variants.py", None, "tcfg"): "strategy_timings.items",
    # s2 因子计算（读 preprocess 块的 candidates）
    ("src/equity_selection/multifactor/s2_preprocess/panels.py", None, "factors_cfg"): "strategy_equity_selection.para.preprocess",
    # 因子库面板构建（进程内调用；读 factors 块）
    ("src/equity_selection/multifactor/factors/panels/panel_builder.py", "_build", "config_dict"): "strategy_equity_selection.para.preprocess",
    # 预处理逐因子化后（2026-11-19）预处理口径不再由 train.yaml 提供；此处只留频率校验
    ("src/equity_selection/multifactor/config/adapter.py", "_validate_freq", "pre_cfg"): "strategy_equity_selection.para.preprocess",
    # 三段行为参数契约（`s6_backtest/strategy.py::SelectionConfig.from_train_spec`）：
    # 2026-11-11 `tuning/spec.py` 解散，块读取点跟着搬到回测阶段的三段实现
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "from_train_spec", "pool"): "stock_candidates",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "from_train_spec", "st"): "strategy_equity_selection",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "from_train_spec", "bt"): "backtest",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "from_train_spec", "para"): "strategy_equity_selection.para",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "from_train_spec", "gf"): "strategy_equity_selection.para.group_filter",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "from_train_spec", "sf"): "strategy_equity_selection.para.single_filter",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "from_train_spec", "cfg"): "@top",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "_derive_timings", "item"): "strategy_timings.items",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "_derive_timings", "bt"): "backtest",
    # 折外汇总的基准装配（2026-11-15：原 run_grid 读点随一次性回测链下线，读点搬到这里）
    ("src/equity_selection/multifactor/s6_backtest/aggregate.py", "bench_curves", "bt"): "backtest",
    # 折外汇总的定稿规则读点（`strategy.select`）：原在 run_grid 里读，随链下线搬到这里
    ("src/equity_selection/multifactor/s6_backtest/aggregate.py", "write_final_alias", "strategy_cfg"): "strategy_equity_selection",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "_derive_stop_grid", "sl"): "strategy_equity_selection.stop_loss",
    ("src/equity_selection/multifactor/s6_backtest/strategy.py", "_derive_stop_grid", "st"): "strategy_equity_selection",
    # s5 合成阶段：`run_composite` 读 composite 块；`weight_schemas_of` 逐键读两个参数子块
    # （`composite.experience` 已于 2026-11-07 删除：9 大类权重真身唯一在
    #  `config/equity_selection/multifactor/train.yaml::s5_composite.experience`）
    ("src/equity_selection/multifactor/s5_composite/compose.py", None, "composite_cfg"): "strategy_equity_selection.para.composite",
    ("src/equity_selection/multifactor/s5_composite/compose.py", "weight_schemas_of", "rp_raw"): "strategy_equity_selection.para.composite.risk_parity",
    ("src/equity_selection/multifactor/s5_composite/compose.py", "weight_schemas_of", "anchor_raw"): "strategy_equity_selection.para.composite.anchor",
    ("src/equity_selection/multifactor/s5_composite/compose.py", "weight_schemas_of", "opt_raw"): "strategy_equity_selection.para.composite.optimizer",
    # 交付物写回的冻结符号（2026-11-11）：训练侧读取并核对（`_check_frozen_signs`）
    ("src/equity_selection/multifactor/s5_composite/compose.py", "_check_frozen_signs", "rp_cfg"): "strategy_equity_selection.para.composite.risk_parity",
    ("src/equity_selection/multifactor/s5_composite/compose.py", "_check_frozen_signs", "opt_cfg"): "strategy_equity_selection.para.composite.optimizer",
    # 交付物写回字段（2026-11-11）：`factor_weights` / `signs` / `preprocess.effective` / `timings[].bench`
    # 的统一校验点（训练配置与 predict.yaml 共用）
    ("src/equity_selection/multifactor/config/adapter.py", "_validate_delivery_fields", "comp"): "strategy_equity_selection.para.composite",
    ("src/equity_selection/multifactor/config/adapter.py", "_validate_delivery_fields", "rp_cfg"): "strategy_equity_selection.para.composite.risk_parity",
    ("src/equity_selection/multifactor/config/adapter.py", "_validate_delivery_fields", "opt_cfg"): "strategy_equity_selection.para.composite.optimizer",
    ("src/equity_selection/multifactor/config/adapter.py", "_validate_delivery_fields", "pre_cfg"): "strategy_equity_selection.para.preprocess",
    ("src/equity_selection/multifactor/config/adapter.py", "_validate_delivery_fields", "eff"): "strategy_equity_selection.para.preprocess.effective",
    # 2026-11-11：字段边界（method）与 para 子块读取点
    ("src/equity_selection/multifactor/config/adapter.py", "validate_para", "para"): "strategy_equity_selection.para",
    ("src/common/util/strategy_method.py", "validate_block", "block"): "strategy_equity_selection",
    ("src/common/util/strategy_method.py", "para_of", "block"): "strategy_equity_selection",
    ("src/timings/block.py", "items_of", "block"): "strategy_timings",
    ("src/equity_selection/multifactor/s7_report/strategy_delivery.py", "_strategy_block", "sel"): "strategy_equity_selection.para",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "ssel"): "strategy_equity_selection.para",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "ev"): "strategy_equity_selection.para.events",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "cf"): "strategy_equity_selection.para.confirm",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "pol"): "strategy_equity_selection.para.events.pub_type_policy",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "_tr3"): "strategy_equity_selection.para.confirm.trend",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "tr"): "strategy_equity_selection.para.confirm.trend",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "_rank"): "strategy_equity_selection.para.rank",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "_py"): "strategy_equity_selection.para.pyramid",
    ("src/equity_selection/earnings_event/event_run.py", None, "tr"): "strategy_equity_selection.para.confirm.trend",
    ("src/equity_selection/earnings_event/event_run.py", None, "cash_cfg"): "strategy_equity_selection.para.cash",
    ("src/equity_selection/earnings_event/event_run.py", None, "stop_cfg"): "strategy_equity_selection.stop_loss",
    ("src/equity_selection/earnings_event/event_run.py", None, "bt_cfg"): "backtest",
    ("src/equity_selection/earnings_event/signals.py", "from_spec", "sl"): "strategy_equity_selection.stop_loss",
    ("src/equity_selection/earnings_event/config_view.py", "validate", "sl"): "strategy_equity_selection.stop_loss",
    ("src/equity_selection/index/study.py", "from_train_spec", "idx_cfg"): "strategy_equity_selection.para.index",
    ("src/equity_selection/index/study.py", "from_train_spec", "para"): "strategy_equity_selection.para",
    ("src/common/util/strategy_method.py", "parse_method", "block"): "strategy_equity_selection",
}

# 已知「不是 YAML 键」的同名变量（DataFrame 行、preset 元信息、单因子参数子字典）——显式忽略，
# 避免把 `row.get("icir")` 之类误判成配置字段。
IGNORE_VARS = {"s", "meta", "p", "row", "record", "item", "day"}


def _declared_fields(block: str) -> set:
    """块路径 → 该块 dataclass 的声明字段名（属性读法只认这些，避免把 `.shape` 当 YAML 键）。"""
    cls = spec_mod.TRAIN_BLOCK_SPECS.get(block)
    if cls is None or not hasattr(cls, "field_names"):
        return set()
    return set(cls.field_names())

def _is_block_path(path: str) -> bool:
    """`path` 是否是注册表里的**块**（`grid_spec.blocks()` 的元素）。"""
    return path in spec_mod.TRAIN_BLOCK_SPECS


def _is_container(path: str) -> bool:
    """`path` 是块，或存在以 `path.` 开头的块（模板缩进 → 块路径的下钻判据）。"""
    return _is_block_path(path) or any(
        b.startswith(path + ".") for b in spec_mod.TRAIN_BLOCK_SPECS)


def _is_pure_container(path: str) -> bool:
    """注册表里有 `path.` 开头的块、但 `path` 自己不是块。

    典型：`strategy_equity_selection.para`（2026-11-11 新增的分组容器）——模板里有这一行、
    代码不会 `get("stock_selection")` 读它，因此 code↔template 双向比对必须跳过。
    """
    if _is_block_path(path):
        return False
    return any(b.startswith(path + ".") for b in spec_mod.TRAIN_BLOCK_SPECS)


SCAN_FILES = sorted({k[0] for k in VAR_BLOCKS})

# 注释密度检查用的「像 YAML 键定义」的行
_KEY_LINE = re.compile(r"^(?P<indent>[ ]*)(?:-[ ]+)?(?P<key>[A-Za-z_][A-Za-z0-9_.]*):(?:[ ]|$)")
_COMMENT_KEY = re.compile(r"^[ ]*#[ ]*(?:-[ ]+)?(?P<key>[A-Za-z_][A-Za-z0-9_.]*):(?:[ ]|$)")

# 动态块：键由代码运行时枚举（criteria 来自 strategy_config、grids 来自 SIGNAL_REGISTRY），
# 静态扫不到，改由 check_dynamic() 校验，不参与「代码 ⟷ 模板」的逐键双向比对。
DYNAMIC_BLOCKS: set = set()      # 阈值表已移出模板（真身 = config/），模板无动态键

#: 「表格式」子块：父字段的注释已写清 说明 / 可调性 / 取值，内部逐键不再要求各写一遍
#: （如 criteria 的 20 个阈值键、confirm 的 5 个档、timings 档位与 params）。
TABLE_BLOCKS = {
    # 阈值表已移出模板（2026-11-03：真身 = config/equity_selection/multifactor/criteria.yaml）
    "strategy_timings.items", "strategy_timings.items.params", "strategy_equity_selection.stop_loss", "strategy_equity_selection.select",
    "validation.split", "strategy_equity_selection.para.composite.anchor", "strategy_equity_selection.para.composite.optimizer",
    "strategy_equity_selection.para.composite.risk_parity",
    # 预处理生效值快照（2026-11-11，交付物写回）：说明写在父字段 `effective` 上
    "strategy_equity_selection.para.preprocess.effective",
}


def _in_table(path: str) -> bool:
    """该字段是否属于「表格式子块」（注释写在父字段上）。"""
    parent = path.rsplit(".", 1)[0] if "." in path else ""
    return parent in TABLE_BLOCKS


#: 阈值表 `train.yaml` 的顶层块（2026-11-03 分阶段结构，与 `strategy_config` 装载器一致；
#: 2026-11-07 第 5 阶段合成参数归并为 `s5_composite` 父块；
#: `time_segments` 删除、`preprocess_implicit` 并入 `preprocess`）
#: 2026-11-19：`preprocess` 顶层块删除（逐因子化 → config/factor_library）
_CRIT_TOP_KEYS = ("common", "s3_single_filter", "s4_group_filter", "s5_composite")

#: **模板刻意省略、但实验仍可显式写**的字段路径（2026-11-03 字段互斥）。
#: 语义：这些字段的真身在 `config/`（常量）或由默认池注入，模板只留注释说明、不再给示例值；
#: 注册表仍保留它们（实验要自定义池时可以不写模板就写 train.yaml）。
#: 其余「归 config」的字段不在此列——它们已从 `grid_spec` 注销，实验写了即报未知字段。
TEMPLATE_OMITTED = {
    # A 股候选池只剩两键（collection/end，模板里列出）；下面这些内联池字段
    # 自 2026-11-13 起**只服务非 A 股线**（美股没有自建指数），A 股模板不列、写了即报错
    "stock_candidates.market",
    "stock_candidates.boards",
    "stock_candidates.exclude_st",
    "stock_candidates.exclude_new_days",
    "stock_candidates.filters",
    "stock_candidates.topk",
    "stock_candidates.guard",
    "stock_candidates.start",
    "stock_candidates.label",
    # 归 config 的常量（已从 grid_spec 注销 → 实验写即报「未知字段」）
    "strategy_equity_selection.para.preprocess.preprocess",
    # 交付物写回的生效值快照（训练侧不写；写了必须与 config 生效值一致）→ 只在父注释里说明
    "strategy_equity_selection.para.preprocess.effective",
    "strategy_equity_selection.para.preprocess.effective.winsorize_k",
    "strategy_equity_selection.para.preprocess.effective.neutralize",
    "strategy_equity_selection.para.preprocess.effective.missing",
    "strategy_equity_selection.para.preprocess.effective.min_n",
    "backtest.max_leverage",
    "backtest.margin_rate",
    "backtest.no_trade_band",
    "strategy_equity_selection.select.min_excess",
    "strategy_equity_selection.select.max_drawdown",
    # 美股成本真身 `config/validation/backtest/cost.yaml::us_defaults`（2026-11-05）；实验仍可显式写
    "backtest.us_cost.broker",
    "backtest.us_cost.slippage_bps",
    "backtest.account_size",
    "backtest.stop_fill",
    # 兼容视图：`strategy_cfg.get("timings")` 由 `strategy_timings.items` 回填
    # （`TrainSpec.strategy_runtime_cfg()`），不是 YAML 键，故模板不列
    "strategy_equity_selection.timings",
}


# --------------------------------------------------------------------------- #
# 一、代码侧：AST 静态扫键
# --------------------------------------------------------------------------- #
def scan_code_keys(files=None):
    """返回 {块路径: {key, ...}}：静态扫 `变量.get("字面量")`。"""
    out = {}

    def _block_of(rel, func, var):
        for key in ((rel, func, var), (rel, None, var)):
            if key in VAR_BLOCKS:
                return VAR_BLOCKS[key]
        return None

    def _var_name(node):
        """`cfg.get(...)` 与 `self.backtest_cfg.get(...)` 都要能识别出变量名。"""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):        # self.xxx_cfg.get("k")
            return node.attr
        return None

    def _visit(node, rel, func, hits):
        for child in ast.iter_child_nodes(node):
            cur_func = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else func
            # 两种读法都算「代码读了该字段」：
            #   cfg.get("k", ...)                —— 缺省在代码里（历史写法）
            #   sc.req(cfg, "k", where=...)      —— 2026-11-03 字段互斥后的必填读法
            hit = None
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                if child.func.attr == "get" and child.args \
                        and isinstance(child.args[0], ast.Constant) \
                        and isinstance(child.args[0].value, str):
                    hit = (_var_name(child.func.value), child.args[0].value)
                elif child.func.attr == "req" and len(child.args) >= 2 \
                        and isinstance(child.args[1], ast.Constant) \
                        and isinstance(child.args[1].value, str):
                    hit = (_var_name(child.args[0]), child.args[1].value)
            if hit:
                var, key = hit
                if var and var not in IGNORE_VARS:
                    block = _block_of(rel, cur_func, var)
                    if isinstance(block, str):
                        hits.setdefault(block, set()).add(key)
                    elif block:                    # 合并视图（single_filter + group_filter）
                        hits.setdefault("__any__", set()).add(key)
            # 属性读法（2026-11-04 函数化后编排层不再用 `.get`）：`report_cfg.title` 这类
            # 具名属性也算「代码读了该字段」；只认该块 dataclass 的声明字段，
            # 因此 `cfg.shape` / `cfg.items` 之类的非字段属性不会被误当成 YAML 键。
            elif isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
                var = child.value.id
                block = _block_of(rel, cur_func, var) if var not in IGNORE_VARS else None
                if isinstance(block, str) and child.attr in _declared_fields(block):
                    hits.setdefault(block, set()).add(child.attr)
            _visit(child, rel, cur_func, hits)

    for rel in (files or SCAN_FILES):
        path = os.path.join(_WS, rel)
        if not os.path.exists(path):
            out.setdefault("@missing", set()).add(rel)
            continue
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=rel)
        _visit(tree, rel, None, out)
    return out


# --------------------------------------------------------------------------- #
# 二、模板侧：解析键 + 注释密度
# --------------------------------------------------------------------------- #
def _comment_keys_of(text):
    """按块收集「注释里以 `key:` 形式写出」的字段（旧式/未启用字段的合法文档形式）。

    返回 {块路径: {key}}。用缩进栈维护当前块路径：缩进 0 的键是顶层块（`backtest:`），
    缩进 2 的 `timings` / `stop_loss` / `select` / `criteria` 视为子块
    （注释归属用「严格更浅的缩进」判定：缩进 2 的注释落在块上，缩进 4 的落在子块上）
    （→ `strategy_timings.items` 等），其余键不改变路径。
    这样 `# ma_fast: 5` 这类旧式平铺字段会记到 `strategy_timings.items` 名下，
    而 `# timings: {...}` 记到 `backtest` 名下，不会互相遮蔽。
    """
    by_block = {"@top": set()}
    stack = [(0, "@top")]           # (indent, 块路径)
    for line in text.splitlines():
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if line.lstrip().startswith("#"):
            m = _COMMENT_KEY.match(line)
            if m:
                path = [p for i, p in stack if i < indent]
                parent = path[-1] if path else "@top"
                sub = f"{parent}.{m.group('key')}"
                # 注释里的键本身是子块容器（`stock_selection:` / `timings:`）→ 记到该子块名下
                by_block.setdefault(sub if _is_container(sub) else parent,
                                    set()).add(m.group("key"))
            continue
        m = _KEY_LINE.match(line)
        if not m:
            continue
        key = m.group("key")
        while len(stack) > 1 and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        sub = f"{parent}.{key}"
        # 2026-11-11：子块判定改成**数据驱动**（`parent.key` 是注册表里的块前缀才下钻），
        # 不再维护硬编码 sub_keys —— 三层嵌套（strategy_equity_selection.para.preprocess）也能认对。
        if indent == 0:
            path = key
        else:
            path = sub if _is_container(sub) else parent
        stack.append((indent, path))
        by_block.setdefault(path, set())
    return by_block


def _summary_of(data) -> dict:
    """模板 YAML → `{块路径: 字段集合}`；容器键按注册表自动下钻（层数不限，2026-11-11）。

    · 字典节点：该块的键集合 = 它的键；其中「`parent.key` 是块/容器前缀」的子键继续下钻；
    · 列表节点（如 `strategy_timings.items` 的档位列表）：该块 = 各元素键的并集；
    · 标量/叶子不下钻。

    这样 `strategy_equity_selection.para.preprocess.candidates` 这类三层路径不用再手写，
    新增嵌套层也不会漏同步。
    """
    out = {"@top": set(data or {})}

    def _walk(prefix: str, node) -> None:
        if isinstance(node, list):
            keys = set()
            for item in node:
                if isinstance(item, dict):
                    keys |= set(item)
            out.setdefault(prefix, set()).update(keys)
            return
        if not isinstance(node, dict):
            return
        out.setdefault(prefix, set()).update(node)
        for key, val in node.items():
            path = f"{prefix}.{key}"
            if _is_container(path):
                _walk(path, val)

    for key, val in (data or {}).items():
        path = str(key)
        if _is_container(path):
            _walk(path, val)
    return out


def _rel(path):
    """工作区相对路径（报错文案统一用相对路径，便于直接复制）。"""
    try:
        return os.path.relpath(path, _WS)
    except ValueError:                      # 不同盘符（Windows）兜底
        return path


def discover_templates():
    """发现模板文件：返回 `({method: path}, problems)`。

    规则（体现「加方法 = 加一个同名 yaml」）：
      · 目录必须存在；
      · 只允许 `*.yaml` 平铺文件；
      · 文件名（去扩展名）必须 ∈ `METHODS`；
      · `METHODS` 里的每条策略线都必须有同名模板。
    """
    problems = []
    if not os.path.isdir(TEMPLATE_DIR):
        return {}, problems + [("template", f"模板目录不存在：{_rel(TEMPLATE_DIR)}")]

    found = {}
    for name in sorted(os.listdir(TEMPLATE_DIR)):
        path = os.path.join(TEMPLATE_DIR, name)
        if os.path.isdir(path):
            problems.append(("template", f"模板目录下不允许子目录：{_rel(path)}"))
            continue
        if not name.endswith(".yaml"):
            problems.append(("template", f"模板目录下只允许 *.yaml：{_rel(path)}"))
            continue
        method = name[: -len(".yaml")]
        if method not in METHODS:
            problems.append(("template",
                             f"模板文件名 {name!r} 不是合法方法名；只允许 "
                             f"{[m + '.yaml' for m in METHODS]}"))
            continue
        found[method] = path

    missing = [m for m in METHODS if m not in found]
    if missing:
        problems.append(("template",
                         f"模板目录缺方法文件 {[m + '.yaml' for m in missing]}；"
                         f"METHODS 里的每条线都必须有模板（{_rel(TEMPLATE_DIR)}）"))
    return found, problems


def scan_template(path):
    """返回 (结构摘要 dict, extra dict, 原始文本)。单文件；多文件请用 `scan_templates()`。"""
    text = open(path, encoding="utf-8").read()
    data = yaml.safe_load(text) or {}
    comment_keys = _comment_keys_of(text)

    def _keys(d):
        return set(d) if isinstance(d, dict) else set()

    # 2026-11-12：择时档位已独立成顶层块 `strategy_timings.items`（2026-11-11 起）；
    # 旧写法 `strategy.timings` 早已下线，继续读它会让 SIGNAL_REGISTRY 的构造签名反射校验
    # 永远拿到空集合（静默空转）。这里改读顶层块。
    st = data.get("strategy_timings") or {}
    timings = st.get("items") or []
    timing_params = {}
    timing_signals = []
    for item in timings:
        if not isinstance(item, dict):
            continue
        sig = item.get("signal")
        if sig:
            timing_signals.append(sig)
            timing_params.setdefault(sig, set()).update(_keys(item.get("params")))
    # 2026-11-11：块路径按缩进/注册表自动还原（支持 strategy_equity_selection.para.* 三层嵌套），
    # 不再手写块名映射；`strategy_timings.items` 的档位列表由 `_summary_of` 取并集。
    summary = _summary_of(data)
    extra = {
        "timing_params": timing_params,
        "timing_signals": timing_signals,
        "grid_item_keys": {},
        "comment_keys": comment_keys,
        # 阈值已移出模板（2026-11-03）：真身在 config/equity_selection/multifactor/criteria.yaml，
        # 由 `_check_criteria_tables()` 直接读文件校验，这里不再从模板抽取阈值。
    }
    return summary, extra, text


def scan_templates():
    """逐份扫描三份模板并合并：返回 `(合并摘要, 合并 extra, 合并注释键, 逐份数据, 问题)`。

    · 合并摘要 = 块路径 → 字段集合的**并集**（等价拆开前的单文件视图）；
    · 逐份数据 = `[(method, path, text, data), …]`，供逐文件检查与报错定位；
    · 问题 = 目录发现阶段的问题（缺文件 / 文件名非法 / 旧单文件残留）。
    """
    paths, problems = discover_templates()
    merged, merged_comment = {}, {}
    merged_extra = {"timing_params": {}, "timing_signals": [], "grid_item_keys": {}}
    loaded = []

    for method in METHODS:
        path = paths.get(method)
        if not path:
            continue
        summary, extra, text = scan_template(path)
        for block, keys in summary.items():
            merged.setdefault(block, set()).update(keys)
        for block, keys in (extra.get("comment_keys") or {}).items():
            merged_comment.setdefault(block, set()).update(keys)
        for sig, params in (extra.get("timing_params") or {}).items():
            merged_extra["timing_params"].setdefault(sig, set()).update(params)
        for sig in extra.get("timing_signals") or []:
            if sig not in merged_extra["timing_signals"]:
                merged_extra["timing_signals"].append(sig)
        loaded.append((method, path, text, yaml.safe_load(text) or {}))

    return merged, merged_extra, merged_comment, loaded, problems


def _path_at(lines, upto):
    """第 `upto` 行键的完整点号路径（按缩进栈还原）。"""
    stack = []
    for i in range(upto + 1):
        m = _KEY_LINE.match(lines[i])
        if not m:
            continue
        indent = m.start("key")
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, m.group("key")))
    return ".".join(k for _, k in stack)


def find_missing_comments(text):
    """每个「像 YAML 键定义」的行，要求同行或上一行有注释。返回 [(行号, 键)]。"""
    lines = text.splitlines()
    bad = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _KEY_LINE.match(line)
        if not m:
            continue
        key = m.group("key")
        if _in_table(_path_at(lines, i)):
            continue
        rest = line[m.end():]
        if "#" in rest or "#" in line[: m.start("key")]:
            continue
        prev = ""
        for j in range(i - 1, -1, -1):
            if lines[j].strip():
                prev = lines[j].strip()
                break
        if prev.startswith("#"):
            continue
        bad.append((i + 1, key))
    return bad


# --------------------------------------------------------------------------- #
# 二·补、可调性标签校验（模板标签 ⇄ config/grid_spec.py 的 kind）
# --------------------------------------------------------------------------- #
def template_field_paths(text):
    """按缩进还原每个键的完整路径：[(path, key, lineno, has_value, comment)]。

    与 `_comment_keys_of` 的区别：这里保留嵌套（`strategy_timings.items.params.fast` 会完整还原），
    用于与 `grid_spec.FIELDS` 的「点号路径」逐字段对齐。
    """
    stack = []           # [(缩进, key)]
    out = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _KEY_LINE.match(line)
        if not m:
            continue
        key = m.group("key")
        indent = m.start("key")
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = ".".join([k for _, k in stack] + [key])
        rest = line[m.end():].strip()
        has_value = bool(rest) and not rest.startswith("#")
        out.append((path, key, i + 1, has_value, _comment_context(lines, i)))
        stack.append((indent, key))
    return out


def _comment_context(lines, i):
    """键行上方紧邻的注释块 + 同行注释（标签就写在这里）。"""
    parts = []
    same = lines[i]
    hash_pos = same.find("#")
    if hash_pos >= 0:
        parts.append(same[hash_pos:])
    j = i - 1
    while j >= 0 and lines[j].strip().startswith("#"):
        parts.append(lines[j])
        j -= 1
    return "\n".join(parts)


def _registry_key(path):
    """模板里的路径 -> 注册表键（顶层键在注册表里挂在 `@top` 下）。"""
    return path if "." in path else f"@top.{path}"


#: 阈值子块已从模板移除（2026-11-03）：真身在 `config/equity_selection/multifactor/criteria.yaml`，
#: 由 `_check_criteria_tables` 直接校验该文件，模板不再平铺阈值。
_DYNAMIC_FIXED_PREFIXES: tuple = ()


def _expected_kind(path):
    """字段路径 -> 期望 kind（无注册返回 None）。支持动态前缀。"""
    fs = grid_spec.FIELDS.get(_registry_key(path))
    if fs is not None:
        return fs.kind, fs
    if path.startswith("strategy_timings.items.params."):
        return grid_spec.SCALAR, None          # 信号参数：每个键都可写数组
    if path.startswith(_DYNAMIC_FIXED_PREFIXES):
        return grid_spec.FIXED, None           # 阈值子块内层：不可调参（理由写在块头）
    return None, None


def check_tags(text, coverage=True, collect=None):
    """每个字段的注释必须以合法标签开头，且标签与 `grid_spec` 的 kind 一致。

    同时做**双向覆盖**：模板字段必须在注册表里（或命中动态前缀）；注册表字段必须出现在模板。

    多文件模式下：逐份调 `coverage=False` 只查标签/格式，`collect` 收集各份出现过的路径，
    最后用合并集合调 `check_registry_coverage()`（避免「另两份没有本方法的 para 段」被判缺失）。
    """
    problems = []
    seen = set()
    for path, key, line_no, has_value, comment in template_field_paths(text):
        seen.add(path)                         # 块头（`pool:` / `params:`）也计入「已列出」
        if collect is not None:
            collect.add(path)
        if not has_value:                      # 块头不要求标签（它的说明写在块前注释里）
            continue
        if _in_table(path):                    # 表格式子块由父字段统一说明
            continue
        want, fs = _expected_kind(path)
        if want is None:
            problems.append(("tag", f"模板第 {line_no} 行字段 {path} 未在 "
                                    f"config/grid_spec.py 注册（补注册表或删字段）"))
            continue
        tags = [t for t in grid_spec.KIND_TAG.values() if t in comment]
        if not tags:
            problems.append(("tag", f"模板第 {line_no} 行字段 {path} 缺可调性标签"
                                    f"（注释里要写清 {'/'.join(grid_spec.KIND_TAG.values())} 之一）"))
            continue
        if len(set(tags)) > 1:
            problems.append(("tag", f"模板第 {line_no} 行字段 {path} 同时出现多个标签 {tags}"))
            continue
        if tags[0] != grid_spec.KIND_TAG[want]:
            problems.append(("tag", f"模板第 {line_no} 行字段 {path} 标签 {tags[0]} 与注册表 kind="
                                    f"{want} 不一致（应为 {grid_spec.KIND_TAG[want]}）"))
            continue
        # 格式：说明在前、可调性标签在后（「不可调参」不要求写理由）
        head = next((ln.strip().lstrip("#").strip() for ln in comment.splitlines() if ln.strip()), "")
        if head.startswith("【"):
            problems.append(("tag", f"模板第 {line_no} 行字段 {path} 的注释以标签开头——"
                                    "应先写这个字段是什么意思，再写可调性"))

    if coverage:
        problems += check_registry_coverage(seen)
    return problems


def check_registry_coverage(seen):
    """注册表字段必须在模板里出现（多文件模式用合并后的 `seen` 调一次）。"""
    problems = []
    for path in grid_spec.FIELDS:
        bare = path[len("@top."):] if path.startswith("@top.") else path
        if (bare in TEMPLATE_OMITTED
                or any(bare.startswith(p + ".") for p in TEMPLATE_OMITTED)):
            continue                      # 模板刻意省略（真身在 config / 默认池），实验仍可写
        if bare not in seen:
            problems.append(("tag", f"注册表字段 {path} 没出现在模板里（模板是字段字典，必须列全）"))
    return problems


# --------------------------------------------------------------------------- #
# 二·补二、枚举取值校验（模板「取值：」行 ⇄ 代码常量）
# --------------------------------------------------------------------------- #
# 枚举字段 -> 合法值来源（真身一律在代码常量里，模板只做镜像）
def _rebalance_modes():
    """调仓频率的**合法全集**：选股四档 + 财报支线的 `event`（只对 method=earnings_trend 生效）。"""
    from equity_selection.earnings_event.config_view import REBALANCE_FREQ
    return tuple(REBALANCE_FREQ)


ENUM_SOURCES = {
    # 板块写「市场内短名」（market 必填后不再出现 cn_main 这种带前缀的全局名）
    "stock_candidates.market": lambda: tuple(board_mod.MARKETS),
    "stock_candidates.boards": lambda: tuple(board_mod.SHORT_BOARDS),
    "strategy_equity_selection.para.composite.weight_schema": lambda: sc.WEIGHT_SCHEMAS,
    "strategy_equity_selection.rebalance_frequency": lambda: _rebalance_modes(),
    "strategy_equity_selection.holding_weight": lambda: sc.HOLDING_WEIGHTS,
    "strategy_timings.items.signal": lambda: tuple(SIGNAL_REGISTRY),
    "strategy_equity_selection.select.rank_by": lambda: RANK_KEYS,
    # 2026-11-03：A 股成本默认改为逐项精确 `itemized`（档位名与旧 `structured` 保留作对照）
    "backtest.cost": lambda: tuple(COST_OPTIONS) + ("itemized", "structured"),
    "backtest.benchmark_pool": lambda: benchmark_choices(),
    "backtest.timing_bench": lambda: timing_bench_choices(),
    # 2026-11-07：空目标语义（`noop` 保持持仓 / `liquidate` 全平仓）属枚举，加进来防「改常量忘改模板」
    "backtest.empty_target": lambda: tuple(EMPTY_TARGET_CHOICES),
}
# 只要求「是某集合的子集」的字段（有序子集 / 列表型枚举）
SUBSET_ENUMS = {"strategy_equity_selection.select.tie_break": lambda: RANK_KEYS}

_VALUE_LINE = re.compile(r"取值：(?P<v>[^\n#]+)")
_TOKEN = re.compile(r"^[A-Za-z0-9_.%\-]+$")


def _tokens_of(comment):
    """从注释里取最近一处「取值：」的枚举 token（忽略中文说明、null 与省略号）。

    取值行允许带中文补充说明（如「main / gem（可选两项组合…）」），因此在第一个中文
    字符 / 左括号 / 中文标点处截断，只按 `/` 切出 ASCII token。
    （2026-11-11 起补 `。；，、`：统一注释格式是「取值：…。缺省：…」，只截中文会把
    最后一个 token 连同「。缺省：无」一起吞掉，导致末项漏检。）
    """
    m = _VALUE_LINE.search(comment)
    if not m:
        return None
    raw = re.split(r"[\u4e00-\u9fff（(。；，、]", m.group("v"))[0]
    toks = [t.strip() for t in raw.split("/")]
    return [t for t in toks if _TOKEN.match(t) and t.lower() != "null"]


def check_enums(text):
    """枚举字段的「取值：」行必须与代码常量一致（防「改了常量忘改模板」）。"""
    problems = []
    for path, _key, line_no, has_value, comment in template_field_paths(text):
        if not has_value or _in_table(path):
            continue
        toks = _tokens_of(comment)
        if toks is None:
            problems.append(("enum", f"模板第 {line_no} 行字段 {path} 缺「取值：」行"
                                     f"（枚举逐项列出、数值给范围）"))
            continue
        src = ENUM_SOURCES.get(path)
        if src is not None:
            want = set(src())
            got = set(toks)
            if got != want:
                miss, extra = sorted(want - got), sorted(got - want)
                problems.append(("enum", f"模板第 {line_no} 行字段 {path} 的取值与代码常量不一致："
                                         f"缺 {miss} / 多 {extra}（代码真身 {sorted(want)}）"))
        elif path in SUBSET_ENUMS:
            want = set(SUBSET_ENUMS[path]())
            extra = sorted(set(toks) - want)
            if extra:
                problems.append(("enum", f"模板第 {line_no} 行字段 {path} 出现非法键 {extra}"
                                         f"（应在 {sorted(want)} 内）"))
    return problems


# --------------------------------------------------------------------------- #
# 二·补三、具名契约 ⇄ 注册表/常量 的双向校验（equity_selection/config/config_contract.py / strategy_schema.py）
# --------------------------------------------------------------------------- #
#: 顶层 YAML 键 ↔ `TrainSpec` 字段名（`out` 在数据类里叫 `out_dir`，语义不变）
TOP_FIELD_ALIAS = {"out": "out_dir"}
#: 反向表（字段名 → YAML 键），校验时把数据类字段名折回注册表键
FIELD_TO_YAML = {v: k for k, v in TOP_FIELD_ALIAS.items()}

#: 交付物（`predict.yaml`）顶层三块（见 `strategy_schema.TOP_BLOCKS`）
STRATEGY_TOP = tuple(ss.TOP_BLOCKS)


def compare_block_fields(block, names, want, block_paths, cls) -> list:
    """一个块的字段集合 ⇄ `grid_spec` 注册表（容器键单独放行，双向报错）。"""
    problems = []
    seen = set(names)
    for key in sorted(seen - set(want)):
        sub = f"{block}.{key}"
        if sub in block_paths or any(b.startswith(sub + ".") for b in block_paths):
            # 子块容器键：`strategy_equity_selection.stop_loss` / `validation.split`（本身是块），
            # 以及 `strategy_equity_selection.para`（2026-11-11 新增的纯分组容器）
            continue
        problems.append(("spec", f"{block}.{key} 在 equity_selection/config/config_contract.py 的 {cls.__name__} 里声明了，"
                                 f"但 grid_spec 注册表没有这个字段（补注册表或删字段）"))
    for key in sorted(set(want) - seen):
        problems.append(("spec", f"{block}.{key} 在 grid_spec 注册表里，但 equity_selection/config/config_contract.py 的 "
                                 f"{cls.__name__} 没有这个字段（补进该块的 dataclass）"))
    return problems


def compare_name_sets(label, cls, want, optional=()) -> list:
    """具名块的字段集合 ⇄ 常量集合：必填必须齐、不许出现既非必填也非可选的键。"""
    problems = []
    names = set(cls.field_names())
    miss = [k for k in want if k not in names]
    extra = [k for k in names if k not in set(want) and k not in set(optional)]
    if miss:
        problems.append(("spec", f"{label} 缺字段 {miss}（补进 {cls.__name__}）"))
    if extra:
        problems.append(("spec", f"{label} 多出字段 {extra}（补进常量表或从 {cls.__name__} 删除）"))
    return problems


def check_spec_schema() -> list:
    """配置侧/交付侧的具名契约 ⟷ 注册表/常量 的双向校验（纯静态反射，秒级）。

    四层：
      1. 块级：`TRAIN_BLOCK_SPECS` 的键 == `grid_spec.blocks()`；
      2. 键级：每块 `dataclass` 字段 == 注册表字段（子块容器键单独放行）；
      3. 叶级：`filters` / `preprocess` / 三张阈值表 / 经验权重 的键 == 代码常量；
      4. 交付契约：`StrategySpec` 及子块 == `strategy_schema.*_KEYS`（必填齐、无野字段）。
    """
    problems = []
    blocks_all = set(grid_spec.blocks())
    have = spec_mod.TRAIN_BLOCK_SPECS

    for block in sorted(blocks_all - set(have)):
        problems.append(("spec", f"块 {block} 在 grid_spec 注册表里，但 TRAIN_BLOCK_SPECS 没有它"
                                 "（补进 equity_selection/config/config_contract.py）"))
    for block in sorted(set(have) - blocks_all):
        problems.append(("spec", f"TRAIN_BLOCK_SPECS 多了块 {block}（grid_spec 注册表里没有）"))

    for block, cls in have.items():
        if block not in blocks_all:
            continue
        want = {fs.name for fs in grid_spec.fields_of(block)}
        names = set(cls.field_names())
        if block == "@top":
            names = {FIELD_TO_YAML.get(n, n) for n in spec_mod.TrainSpec.TOP_FIELDS}
        problems += compare_block_fields(block, names, want, blocks_all, cls)

    # ---- 叶级：内层结构必须与代码常量逐键一致 ----
    problems += compare_name_sets("stock_candidates.filters[i]", spec_mod.PoolFilterSpec,
                                  set(pools_mod.FILTER_KEYS))
    # 预处理真身已迁到 config/factor_library（逐因子），这里只校验交付物快照的骨架
    problems += compare_name_sets("strategy_equity_selection.para.preprocess.effective",
                                  spec_mod.PreprocessConfigSpec,
                                  {"per_factor", "missing"})
    # 门槛唯一真身：config 的 s3_single_filter.step1_ic.by_freq（四档 × 7 键，无 min_periods），
    # 键集必须与 spec_mod.FreqCriteria 一致
    for _fr, meta in sc.FREQ_CRITERIA.items():
        problems += compare_name_sets("config::s3_single_filter.step1_ic.by_freq[<freq>]",
                                      spec_mod.FreqCriteria, set(meta))
        break


    # ---- 交付契约（2026-11-11）：predict.yaml = train.yaml 的参数子集 ----
    # 只校验「顶层三块都在训练字段表里」：字段级校验直接由 `adapter.parse_config_blocks`
    # 在运行时把关（同一份 grid_spec），这里不再维护第二套字段表。
    for block in STRATEGY_TOP:
        if block == "name":
            continue
        if block not in blocks_all:
            problems.append(("spec", f"交付物顶层块 {block} 不在 grid_spec 注册表里"
                                     "（predict.yaml 必须是 train.yaml 的子集）"))
    for block in ss.FORBIDDEN_TOP:
        if block in STRATEGY_TOP:
            problems.append(("spec", f"交付物顶层不许出现训练专用块 {block}"))
    return problems


# --------------------------------------------------------------------------- #
# 三、比对
# --------------------------------------------------------------------------- #
def _fmt(block, key):
    return f"@top.{key}" if block == "@top" else f"{block}.{key}"


def _declared_names(block: str) -> set:
    """块 → 该块契约 dataclass 声明过的**字段名**（= 代码确实会读的键）。

    2026-11-16 起配置装载是**声明式**：`parse_config_blocks` 先按 `grid_spec` 的顶层块清单认块、
    再把块内未知键判死，块内字段由 `TRAIN_BLOCK_SPECS[block]` 的 dataclass 声明
    （`PoolSpec` / `BacktestSpec` …）。因此「契约里声明了」等价于「代码读了」——
    逐键 `x.get("k")` 的写法在这批块里已经不存在，只认它会把整块字段误报成「代码已不读」。
    `@top` 要额外折回 YAML 键名（`out_dir` → `out`），并把六个顶层块名本身算进来。
    """
    if block == "@top":
        names = {FIELD_TO_YAML.get(name, name) for name in spec_mod.TrainSpec.TOP_FIELDS}
        return names | {name for name in spec_mod.TRAIN_BLOCK_SPECS
                        if "." not in name and name != "@top"}
    return _declared_fields(block)


def compare(code_keys, tmpl_keys, tmpl_comment_keys):
    """返回问题清单 [(类别, 消息)]。类别：code_only / tmpl_only。

    tmpl_comment_keys：{块: {key}}（按块记账）或 {key}（兼容旧调用，一律记到 @top）。
    """
    problems = []
    per_block = {"@top": set(tmpl_comment_keys)} if isinstance(tmpl_comment_keys, set) \
        else dict(tmpl_comment_keys or {})
    documented = {}
    for block, keys in tmpl_keys.items():
        documented[block] = set(keys) | set(per_block.get(block, ()))

    any_read = set(code_keys.get("__any__", set()))
    for block, keys in code_keys.items():
        if block == "__any__":
            continue
        tset = documented.get(block, set())
        for k in sorted(keys - tset):
            if _is_pure_container(_fmt(block, k)):
                continue                  # 纯分组容器（如 strategy_equity_selection.para）不是字段
            if (_fmt(block, k) in TEMPLATE_OMITTED
                    or any(_fmt(block, k).startswith(p + ".") for p in TEMPLATE_OMITTED)):
                continue                  # 模板刻意省略（真身在 config / 默认池），实验仍可写
            where = "experiment/keep/train_template/equity_selection/<method>.yaml"
            problems.append(("code_only",
                             f"新增字段未进模板：{_fmt(block, k)} —— 请补进 {where} 的 "
                             f"{'顶层' if block == '@top' else block} 块并加注释"))
    for block, keys in tmpl_keys.items():
        if block in DYNAMIC_BLOCKS or _is_pure_container(block):
            continue
        cset = set(code_keys.get(block, set())) | any_read
        declared = _declared_names(block)          # 声明式读法（契约 dataclass）也算「读了」
        for k in sorted(keys - cset):
            if _is_pure_container(_fmt(block, k)):
                continue                  # 纯分组容器不是字段（比对在其子块上做）
            if k in declared:
                continue                  # 契约里声明过：装载层按声明解析，不是死字段
            problems.append(("tmpl_only",
                             f"模板字段代码已不读：{_fmt(block, k)} —— 代码里没有对应的 `*.get(\"{k}\")`，"
                             f"确认后从模板删除（或补回消费方）"))
    return problems


def _num_bad(value):
    """阈值必须是数值标量（布尔/None/列表/映射都不行——阈值不做网格）。"""
    return isinstance(value, bool) or not isinstance(value, (int, float))


def _check_criteria_tables(crit_cfg=None):
    """校验阈值表真身 `config/equity_selection/multifactor/criteria.yaml`（2026-11-03 分阶段结构）。

    规则：顶层只允许 `common` / `s3_single_filter` / `s4_group_filter` / `s5_composite`；
    每个步骤块的键集与 `strategy_config` 的 `*_KEYS` 常量**恰好相等**（缺键/多键都报错）；
    `by_freq` 四档齐全、每档 8 键精确匹配（`min_periods` 已改为自动推导，多一个 `signal_ar1_min`）；
    值必须是数值标量（`judge_periods` / `stride_periods` / `mode` / `seed_factor` 除外）；
    `judge_periods` / `stride_periods` 还必须按四档齐全且为正整数（单位 = 该频率的期）。
    `crit_cfg` 可注入（自检用），缺省读真实文件。
    """
    problems = []
    cfg = crit_cfg if crit_cfg is not None else _params.train()
    top = set(cfg)
    for k in sorted(top - set(_CRIT_TOP_KEYS)):
        problems.append(("criteria", f"config 出现未知顶层键 {k}：只允许 {list(_CRIT_TOP_KEYS)}"))
    for k in sorted(set(_CRIT_TOP_KEYS) - top):
        problems.append(("criteria", f"config 缺顶层块 {k}"))

    def _chk(block, keys, where, non_numeric=()):
        got = set(block or {})
        for k in sorted(set(keys) - got):
            problems.append(("criteria", f"config 的 {where} 缺键 {k}"))
        for k in sorted(got - set(keys)):
            problems.append(("criteria", f"config 的 {where} 多键 {k}（该块应为 {list(keys)}）"))
        for k, v in (block or {}).items():
            if k in non_numeric:
                continue
            if _num_bad(v):
                problems.append(("criteria", f"config 的 {where}.{k}={v!r} 非数值：阈值必须写具体数字"))

    _freqs = tuple(getattr(sc, "_FREQ_TIERS", ("daily", "weekly", "monthly", "quarterly")))

    def _chk_freq_map(block, key, where):
        """按频率档的四键映射：四档必须齐全、每档是数值标量。

        2026-11-07 起稳定性第 2 步的四个参数按档给值（同一个数字在日频与季频上含义差 60 倍），
        `_chk` 的「非数值」检查会把 mapping 判成错，所以单独走这一条。
        """
        v = (block or {}).get(key)
        if not isinstance(v, dict):
            problems.append(("criteria",
                             f"config 的 {where}.{key}={v!r} 必须是按频率档的四键映射"))
            return
        miss = [f for f in _freqs if f not in v]
        extra = [f for f in v if f not in _freqs]
        if miss or extra:
            problems.append(("criteria",
                             f"config 的 {where}.{key} 缺档 {miss} / 多档 {extra}"))
        for f, x in v.items():
            if _num_bad(x):
                problems.append(("criteria", f"config 的 {where}.{key}.{f}={x!r} 非数值"))

    _chk(cfg.get("common") or {}, sc.COMMON_KEYS, "common")
    s3 = cfg.get("s3_single_filter") or {}
    s4 = cfg.get("s4_group_filter") or {}
    _chk(s3.get("step1_ic") or {}, sc.S3_STEP1_IC_KEYS, "s3_single_filter.step1_ic",
         non_numeric=("by_freq", "small_sample", "t_alpha"))
    # 显著性判据的二分块（2026-11-18）：键集恰为 (large_n, small_n)，且必须都是数值标量。
    # ⚠️ 两值单位不同（临界值 / 名义水平），校验只保证「是数」，语义靠配置注释与文档守。
    _ta = (s3.get("step1_ic") or {}).get("t_alpha") or {}
    _chk(_ta, sc.T_ALPHA_KEYS, "s3_single_filter.step1_ic.t_alpha")
    if _ta:
        try:
            _large, _small = float(_ta["large_n"]), float(_ta["small_n"])
            if _large <= 0:
                problems.append(("criteria",
                                 f"s3_single_filter.step1_ic.t_alpha.large_n={_large} 非法："
                                 f"它是 n>=n_cut 的 t 临界值，必须为正"))
            if not (0.0 < _small < 1.0):
                problems.append(("criteria",
                                 f"s3_single_filter.step1_ic.t_alpha.small_n={_small} 非法："
                                 f"它是 n<n_cut 的名义水平，必须落在 (0,1)"))
        except (TypeError, ValueError):
            pass            # 非数值已由上面的 _chk 报出，不重复报
    # 小样本分档块（2026-11-18）：5 键必须齐全且都是数值标量
    _chk((s3.get("step1_ic") or {}).get("small_sample") or {}, sc.SMALL_SAMPLE_KEYS,
         "s3_single_filter.step1_ic.small_sample")
    _stab = s3.get("step2_stability") or {}
    _chk(_stab, sc.S3_STEP2_STABILITY_KEYS, "s3_single_filter.step2_stability",
         non_numeric=("insignificant_ratio_max", "regime", "yearly", "roll"))
    _chk_freq_map(_stab, "insignificant_ratio_max", "s3_single_filter.step2_stability")
    _reg = _stab.get("regime") or {}
    _chk(_reg, sc.S3_STEP2_REGIME_KEYS, "s3_single_filter.step2_stability.regime",
         non_numeric=("min_seg_periods", "reverse_ratio_max"))
    _chk_freq_map(_reg, "min_seg_periods", "s3_single_filter.step2_stability.regime")
    _chk_freq_map(_reg, "reverse_ratio_max", "s3_single_filter.step2_stability.regime")
    _yr = _stab.get("yearly") or {}
    _chk(_yr, sc.S3_STEP2_YEARLY_KEYS, "s3_single_filter.step2_stability.yearly",
         non_numeric=("min_rows", "reverse_ratio_max"))
    _chk_freq_map(_yr, "min_rows", "s3_single_filter.step2_stability.yearly")
    _chk_freq_map(_yr, "reverse_ratio_max", "s3_single_filter.step2_stability.yearly")
    _chk(_stab.get("roll") or {}, sc.S3_STEP2_ROLL_KEYS,
         "s3_single_filter.step2_stability.roll")
    _s3_st = s3.get("step3_stratify") or {}
    _chk(_s3_st, sc.S3_STEP3_STRATIFY_KEYS,
         "s3_single_filter.step3_stratify",
         non_numeric=("judge_periods", "stride_periods"))
    # 判断期 / 步长：**按频率档**给值（单位 = 该频率的期，2026-11-07 起）
    for _k in ("judge_periods", "stride_periods"):
        _v = _s3_st.get(_k)
        if not isinstance(_v, dict):
            problems.append(("criteria",
                             f"config 的 s3_single_filter.step3_stratify.{_k}={_v!r} "
                             f"必须是按频率档的四键映射"))
            continue
        _miss = [f for f in _freqs if f not in _v]
        _extra = [f for f in _v if f not in _freqs]
        if _miss or _extra:
            problems.append(("criteria",
                             f"config 的 s3_single_filter.step3_stratify.{_k} "
                             f"缺档 {_miss} / 多档 {_extra}"))
        for _f, _x in _v.items():
            _seq = _x if isinstance(_x, (list, tuple)) else [_x]
            if (not _seq) or any((not isinstance(h, int)) or isinstance(h, bool) or h < 1
                                 for h in _seq):
                problems.append(("criteria",
                                 f"config 的 s3_single_filter.step3_stratify.{_k}.{_f}="
                                 f"{_x!r} 非法：必须是正整数（期数），judge_periods 为递增列表"))
    _chk(s4.get("common") or {}, sc.S4_COMMON_KEYS, "s4_group_filter.common")
    _chk(s4.get("step1_factor_value_corr") or {}, sc.S4_STEP1_FACTOR_VALUE_CORR_KEYS,
         "s4_group_filter.step1_factor_value_corr")
    _chk(s4.get("step2_ic_corr") or {}, sc.S4_STEP2_IC_CORR_KEYS,
         "s4_group_filter.step2_ic_corr")
    _chk(s4.get("step3_collinearity") or {}, sc.S4_STEP3_COLLINEARITY_KEYS,
         "s4_group_filter.step3_collinearity")
    _chk(s4.get("step4_fama_macbeth") or {}, sc.S4_STEP4_FAMA_MACBETH_KEYS,
         "s4_group_filter.step4_fama_macbeth")
    # 2026-11-16：`step4_confirm`（单折 holdout 复核）整块删除，config 里出现即判红
    # （`_chk` 的键集相等语义已覆盖：`s4` 块多出未知子块会在块集校验处报错）

    # 频率档：四档齐全、每档 8 键精确匹配（无 min_periods；含 signal_ar1_min）
    by_freq = (s3.get("step1_ic") or {}).get("by_freq") or {}
    if not by_freq:
        problems.append(("criteria", "config 的 s3_single_filter.step1_ic.by_freq 缺整块："
                                    "四档门槛（daily/weekly/monthly/quarterly）必须写全"))
    for f, meta in sc.FREQ_CRITERIA.items():
        tier = by_freq.get(f) or {}
        if not tier:
            problems.append(("criteria",
                             f"config 的 s3_single_filter.step1_ic.by_freq 缺 {f} 档：四档必须齐全"))
            continue
        miss, more = sorted(set(meta) - set(tier)), sorted(set(tier) - set(meta))
        if miss or more:
            problems.append(("criteria", f"s3_single_filter.step1_ic.by_freq[{f}] 键不齐："
                                        f"缺 {miss} / 多 {more}（该档应为 {sorted(meta)}）"))
        for k, v in tier.items():
            if _num_bad(v):
                problems.append(("criteria", f"s3_single_filter.step1_ic.by_freq[{f}].{k}={v!r} "
                                            f"非数值：阈值必须写具体数字"))

    # ---- 训练常量区（2026-11-03 把分散的训练参数并入 train.yaml）----
    # 2026-11-07：`time_segments` 删除（划分几何真身在实验 `validation` 块）、
    # `preprocess_implicit` 并入 `preprocess`（唯一真身，缺键即报错）。
    if "preprocess" in cfg:
        problems.append(("criteria", "train.yaml 不再有 preprocess 块（2026-11-19 逐因子化）："
                                    "预处理真身 = config/factor_library/*.yaml::equity_selection"))
    _s5 = cfg.get("s5_composite") or {}
    _chk(_s5, sc.S5_COMPOSITE_KEYS, "s5_composite",
         non_numeric=("weight_schema_params", "experience", "missing"))
    _chk(_s5.get("weight_schema_params") or {}, sc.WEIGHT_SCHEMA_PARAM_KEYS,
         "s5_composite.weight_schema_params")
    _chk(_s5.get("experience") or {}, sc.EXPERIENCE_KEYS, "s5_composite.experience")
    return problems


#: 语义互斥白名单：**同名但含义不同**的键（放行，不算重复定义）
EXCLUSIVE_ALLOW = {
    "predict_days": "模板 strategy_equity_selection.para.single_filter.predict_days（评估档 1/5/20）"
                    "vs config 频率档的 predict_days（频率→forward 天数）",
    "label": "模板 stock_candidates.label（池展示名）vs config benchmark/custom/smallFreeCapLiq.yaml::label（指数名）",
    "start": "模板 stock_candidates.start（实验区间）vs config benchmark/custom/smallFreeCapLiq.yaml::start（指数起点）",
    "boards": "模板 stock_candidates.boards（选股板块）vs config benchmark/custom/smallFreeCapLiq.yaml::boards（指数成分板块）",
    "annualize": "config timings.annualize（契约常量，模板不出现）",
    "exclude_st": "模板/实验可显式写 vs config benchmark/custom/smallFreeCapLiq.yaml（默认池口径，缺键才注入）",
    "exclude_new_days": "同上",
    # 2026-11-12 benchmark 定义进 config（official_index.yaml / custom/*.yaml）：
    # `key` = 基准注册 key、`market` = 指数所属市场，与模板里的同名字段（策略 market / 键名）语义不同
    "key": "config benchmark/{official_index,custom/*}.yaml 的注册 key（指数标识）vs 模板里的字段名",
    "market": "config benchmark/official_index.yaml 的指数市场（cn/us）vs 模板 stock_candidates.market（选股市场）",
    "factors": "模板 strategy_equity_selection.para.composite.factors（入选因子集）vs config factor_sets.yaml 的集合成员清单",
    "seed": "模板 strategy_equity_selection.para.seed（固定因子清单，跳过筛选）vs config s3_single_filter.step1_ic.small_sample.seed（自助法随机种子，整数）",
    # 2026-11-16：模板切分几何改用月（`train_months` / `test_months`），
    # config 里同名不同义的仍是择时折外确认的**年**字段（`step7_confirm`），二者不再同名。
    # 2026-11-16：选股侧 `seed_factor` 已整体下线（模板不再有该键），此处只剩择时的同名键，
    # 不再构成「同名不同义」冲突，故不登记。
    "n_groups": "模板 strategy_equity_selection.para.composite.risk_parity.n_groups（分位组数）vs config s3 step3_stratify.n_groups（分层组数）",
    # 2026-11-13：`no_trade_band` / `margin_rate` / `beta` 已收敛为**只存在于 config**，
    # 因此**不再登记**在这里——模板或实验再写同名字段会被本项直接判红（这正是我们要的护栏）。
    # 2026-11-11：交付物写回的预处理**生效值快照**（模板 preprocess.effective）与 config 里的
    # 真身同名不同物——前者是「这次训练实际用了什么」的留痕，后者是唯一可改的口径。
    "winsorize_k": "模板 strategy_equity_selection.para.preprocess.effective（交付物快照）vs "
                   "config equity_selection/multifactor/train.yaml::preprocess（真身）",
    "neutralize": "同上（effective 快照 vs config 真身）",
    "size_exempt": "同上（effective 快照 vs config 真身）",
    "missing": "同上（effective 快照 vs config 真身；predict.yaml 里的 missing 属线上 IC 参数）",
    "min_n": "同上（effective 快照 vs config 真身；predict/timing 里的 min_n 属各自监控参数）",
    # 2026-11-13 config 侧改 glob 全扫后暴露的「同名不同义」（原先靠硬编码清单被动跳过）：
    # ① 择时因子库参数（config/factor_library/** 每个因子的 `timing.params` 是「因子 → 标量参数」映射，
    #    名字对齐 `src/timings/factors/` 的因子签名），与策略模板里的取值字段无关。
    "window": "config factor_library 择时因子参数 vs 模板字段值（语义无关）",
    "ma_window": "同上（择时因子参数；选股的 confirm.ma_window 在实验 train.yaml，不在 config）",
    "fast": "同上（择时因子参数）",
    "slow": "同上（择时因子参数）",
    "k": "同上（择时因子参数）",
    "lookback": "同上（择时因子参数）",
    "norm_window": "同上（择时因子参数）",
    "min_obs": "同上（择时因子参数）",
    "signal": "config factor_library 因子参数 vs 模板 strategy_timings.items[].signal（信号名枚举）",
    # ② 数据层运行时开关 vs 策略/择时模板里的同名开关
    "enabled": "config data/fetch.yaml 抓数链路开关 vs 模板 strategy_timings.items[].enabled（择时档开关）",
    "workers": "config data/fetch.yaml 并发数 vs 模板里的并发/网格参数",
    # ③ 线上策略标识 vs 实验名（2026-11-13 起线上标识 = predict/<策略名>/predict.yaml 的 name；
    #    登记表 config/inference/lines.yaml 已删除）
    "name": "config 里各表的 name 键 vs 模板 name（实验名）；线上策略标识在 predict/<策略名>/predict.yaml",
    # ④ 小微盘温度计（2026-11-17 新增的只读看板配置）：不参与任何策略，字段名与模板同形但语义无关
    "factor": "config timings/gauge.yaml::dimensions.*.items[].factor（温度计每个指标的择时因子名）"
              "vs 模板 strategy_equity_selection.para.composite.factors（选股入选因子集）",
    "weight": "config timings/gauge.yaml::dimensions.*.weight（温度计维度权重）"
              "vs 模板 composite.factors[i].weight（因子合成权重）",
}

#: **已知待迁移**的重复键：只告警不判红。2026-11-03 迁移完成后已清空——
#: 现在 config 与模板**零同名重复**，任何新增重复都会直接判红（不再需要这张表）。
EXCLUSIVE_PENDING: set = set()


def _leaf_names(d, prefix="", out=None):
    """嵌套 dict → 叶子键名集合（列表里的 dict 也展开；只保留叶子名，忽略路径）。"""
    if out is None:
        out = set()
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, dict):
                _leaf_names(v, f"{prefix}.{k}", out)
            elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                for x in v:
                    _leaf_names(x, f"{prefix}.{k}[]", out)
            else:
                out.add(str(k))
    return out


def _read_templates():
    """读全部模板 YAML（纯静态，不解析成 spec）：`{method: dict}`。"""
    paths, _problems = discover_templates()
    out = {}
    for method in METHODS:
        path = paths.get(method)
        if not path:
            continue
        with open(path, encoding="utf-8") as f:
            out[method] = yaml.safe_load(f) or {}
    return out


def check_exclusivity(tmpl=None):
    """**config 与模板字段互斥**（2026-11-03 用户规则）：同一语义只允许一处定义。

    判定：把模板与 `config/**/*.yaml` 都展平成叶子键名，同名即视为重复——
    `EXCLUSIVE_ALLOW` 放行语义不同者（每条必须写理由），`EXCLUSIVE_PENDING` 只告警（待迁移）。
    返回 `(errors, pending)`；`errors` 才是判红项。

    2026-11-13：config 侧改为 **glob 全扫**（原先硬编码清单漏项，导致
    `validation/score.yaml::beta` 与已删的 `equity_selection/earnings_event/signals.yaml`
    的同名重叠长期未被拦下）；财报线不再豁免——它现在没有任何 config 文件。
    """
    errors, pending = [], []
    if tmpl is not None:
        tmpl_leaves = _leaf_names(tmpl)
    else:                                  # 多文件：三份叶子键名取并集
        tmpl_leaves = set()
        for _data in _read_templates().values():
            tmpl_leaves |= _leaf_names(_data)
    seen = {}
    # benchmark 配置（official_index.yaml + custom/*.yaml，2026-11-12）**不参与**本项比对：
    # 它是「指数定义」域，字段名与策略模板天然重名（key / market / candidates / benchmark_pool），
    # 而同名字段语义完全不同（指数 key vs 字段名、指数市场 vs 选股市场）。
    cfg_root = _params.config_root()
    _rels = sorted(
        os.path.relpath(os.path.join(_dir, _f), cfg_root).replace(os.sep, "/")
        for _dir, _subdirs, _files in os.walk(cfg_root)
        for _f in _files if _f.endswith((".yaml", ".yml"))
    )
    for rel in _rels:
        if rel.startswith("benchmark/"):
            continue
        # 股票候选池配置（2026-11-13）：与 benchmark/ 同理——字段名（op / value / unit / window）
        # 是「池条件」的子键，与策略模板的 filters 字段字典天然重名，语义不同域，不参与本项比对。
        if rel.startswith("equity_candidates/"):
            continue
        # 统一因子库（2026-11-19）：`factor_library/**` 里是**因子参数**（window / n / k …），
        # 与策略模板的「字段字典」是不同域，且「一因子一行」天然重复这些参数名，不参与本项比对。
        if rel.startswith("factor_library/"):
            continue
        try:
            data = _params.load(rel)
        except SystemExit:
            continue
        for name in sorted(_leaf_names(data)):
            if name not in tmpl_leaves:
                continue
            seen.setdefault(name, []).append(rel)
    for name, files in sorted(seen.items()):
        if name in EXCLUSIVE_ALLOW:
            continue
        msg = f"「{name}」同时出现在 config（{', '.join(sorted(set(files)))}）与模板"
        if name in EXCLUSIVE_PENDING:
            pending.append(("exclusive_pending", msg))
        else:
            errors.append(("exclusive", msg + "：同一字段只允许一处真身"))
    return errors, pending


def check_dynamic(summary, extra):
    """动态键（运行时枚举）的反射校验：阈值表（config）+ 择时档 + 止损字段。"""
    problems = _check_criteria_tables()

    timing_item = summary.get("strategy_timings.items") or set()
    for required in ("enabled", "signal", "params"):
        if required not in timing_item:
            problems.append(("timings", f"strategy_timings.items 缺字段 {required}"))
    for required in ("enabled", "pct"):
        if required not in (summary.get("strategy_equity_selection.stop_loss") or set()):
            problems.append(("stop_loss", f"strategy_equity_selection.stop_loss 缺字段 {required}"))

    for sig, params in (extra.get("timing_params") or {}).items():
        cls = SIGNAL_REGISTRY.get(sig)
        if cls is None:
            problems.append(("timings", f"timings 里的信号 {sig} 不在 SIGNAL_REGISTRY（可选 {sorted(SIGNAL_REGISTRY)}）"))
            continue
        import inspect
        sig_params = set(inspect.signature(cls).parameters) - EXCLUDE_PARAMS
        required = set(sig_params)
        for group in MUTEX_PARAMS.get(sig, ()):
            present = [k for k in group if k in params]
            if not present:
                problems.append(("timings",
                                 f"timings[{sig}].params 必须写 {list(group)} 之一（互斥；模板要给出完整示例）"))
            elif len(present) > 1:
                problems.append(("timings",
                                 f"timings[{sig}].params 同时写了 {present}——它们互斥，只能留一个"))
            required -= set(group)          # 组内已单独判定，不再逐键要求
        for k in sorted(params - sig_params):
            problems.append(("timings", f"timings[{sig}].params 多了 {k}：该信号只接受 {sorted(sig_params)}"))
        for k in sorted(required - params):
            problems.append(("timings", f"timings[{sig}].params 缺 {k}：该信号接受 {sorted(sig_params)}，模板应写全"))
    for sig, keys in (extra.get("grid_item_keys") or {}).items():
        cls = SIGNAL_REGISTRY.get(sig)
        if cls is None:
            continue
        import inspect
        sig_params = set(inspect.signature(cls).parameters) - EXCLUDE_PARAMS
        for k in sorted(keys - sig_params):
            problems.append(("grids", f"tune.grids[{sig}] 出现未知参数 {k}（该信号接受 {sorted(sig_params)}）"))
    return problems


def check_top_level(summary):
    problems = []
    for k in sorted(summary.get("@top") or set()):
        if k not in TOP_KEYS:
            problems.append(("top", f"模板顶层出现未知键 {k}（合法：{sorted(TOP_KEYS)}）"))
    return problems


def check_method_binding(loaded):
    """文件名 ⟷ `method` ⟷ `para` 键集：三者的绑定必须严格一致。

    `loaded` = `[(method, path, text, data), …]`（`scan_templates()` 的产物）。
    """
    problems = []
    for method, path, _text, data in loaded:
        name = os.path.basename(path)
        block = data.get("strategy_equity_selection")
        if not isinstance(block, dict):
            problems.append(("method", f"{name} 缺 strategy_equity_selection 块（必须是映射）"))
            continue
        got = block.get("method")
        if got != method:
            problems.append(("method",
                             f"{name} 的 strategy_equity_selection.method={got!r} 与文件名不一致"
                             f"（应为 {method!r}）"))
        para = block.get("para")
        if para is None:
            para = {}
        if not isinstance(para, dict):
            problems.append(("method", f"{name} 的 strategy_equity_selection.para 必须是映射"))
            continue
        want = set(METHOD_PARA_KEYS[method])
        got_keys = set(para)
        miss = sorted(want - got_keys)
        extra = sorted(got_keys - want)
        if miss:
            problems.append(("method",
                             f"{name} 的 para 缺 method={method} 的专属子块 {miss}"
                             f"（必须写全 {sorted(want)}）"))
        if extra:
            owners = [m for m, keys in METHOD_PARA_KEYS.items()
                      if m != method and set(keys) & set(extra)]
            hint = f"（这些键属于 {owners}）" if owners else ""
            problems.append(("method",
                             f"{name} 的 para 出现 method={method} 不可用的键 {extra}{hint}；"
                             f"可用 {sorted(want)}"))
    return problems


#: 跨文件「公共块一致」比对时跳过的路径（这些本来就按 method 分叉 / 档位数不同）。
_COMMON_SKIP_PREFIXES = ("strategy_equity_selection.para", "strategy_timings")
_COMMON_SKIP_KEYS = {"strategy_equity_selection": {"method", "para"}}
def _common_view(data):
    """一份模板的「公共字段视图」：`{块路径: 键集合}`，剔除方法专属段与择时档。"""
    view = {}
    for block, keys in _summary_of(data).items():
        if any(block == p or block.startswith(p + ".") for p in _COMMON_SKIP_PREFIXES):
            continue
        view[block] = set(keys) - _COMMON_SKIP_KEYS.get(block, set())
    return view


def check_common_consistency(loaded):
    """三份模板的公共块必须完全一致（允许重复、禁止漂移）。

    比对口径：块路径 → 键集合，剔除 `strategy_equity_selection.{method,para}` 与 `strategy_timings.*`；
    以 `multifactor.yaml` 为基准（缺失时取第一个可用文件）。
    """
    views = {method: _common_view(data) for method, _path, _text, data in loaded}
    if len(views) < 2:
        return []
    base_method = "multifactor" if "multifactor" in views else sorted(views)[0]
    base = views[base_method]
    problems = []
    for method, view in sorted(views.items()):
        if method == base_method:
            continue
        for block in sorted(set(base) - set(view)):
            problems.append(("common",
                             f"{method}.yaml 缺块 {block}（{base_method}.yaml 有）"))
        for block in sorted(set(view) - set(base)):
            problems.append(("common",
                             f"{method}.yaml 多出块 {block}（{base_method}.yaml 没有）"))
        for block in sorted(set(base) & set(view)):
            miss = sorted(base[block] - view[block])
            extra = sorted(view[block] - base[block])
            if miss or extra:
                problems.append(("common",
                                 f"{method}.yaml 的 {block} 与 {base_method}.yaml 不一致："
                                 f"缺 {miss} / 多 {extra}"))
    return problems


def check_renderable(paths):
    """三份模板分别走各自策略线的配置加载入口（只解析、不读行情数据）。

    目的：抓「拆开后结构不完整」——静态字段校验通过、但真实 loader 拒绝的配置。
    """
    problems = []

    def _run(method, loader):
        path = paths.get(method)
        if not path:
            return
        try:
            loader(path)
        except SystemExit as e:
            msg = str(e) or repr(getattr(e, "code", ""))
            problems.append(("renderable", f"{method}.yaml 被 {method} 线拒绝：{msg}"))
        except Exception as e:                      # noqa: BLE001 —— 任何解析异常都要报出来
            problems.append(("renderable",
                             f"{method}.yaml 解析异常（{type(e).__name__}）：{e}"))

    def _multifactor(p):
        from equity_selection.multifactor.config.adapter import load_train_spec
        load_train_spec(p)

    def _earnings(p):
        from equity_selection.earnings_event.config_view import load_spec
        load_spec(p)

    def _index(p):
        from equity_selection.config.train_loader import load_train_spec
        from equity_selection.index.study import INDEX_HOOKS
        load_train_spec(p, hooks=INDEX_HOOKS)

    _run("multifactor", _multifactor)
    _run("earnings_trend", _earnings)
    _run("index", _index)
    return problems


# --------------------------------------------------------------------------- #
# 二·补四、--print-schema：把两份契约的字段表打成 Markdown（打印留档用）
# --------------------------------------------------------------------------- #
def _type_and_doc(cls, name):
    """取字段的类型与 `Annotated` 说明（类型注解是唯一真源，不再另存一份表）。"""
    hints = get_type_hints(cls, include_extras=True)
    tp = hints.get(name)
    desc = ""
    if get_origin(tp) is Annotated:
        args = get_args(tp)
        tp = args[0]
        desc = str(args[1]) if len(args) > 1 else ""
    if isinstance(tp, type):
        return tp.__name__, desc
    text = re.sub(r"factor_stock_selection\.config\.(spec|strategy_schema)\.", "", str(tp))
    return text.replace("typing.", ""), desc


def _print_table(title, rows, headers):
    print(f"\n### {title}\n")
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        print("| " + " | ".join(str(c).replace("|", "/") for c in row) + " |")


def print_adapter():
    """打印 `train.yaml` 的完整字段表（块 → 字段 → 类型 → 可调性 → 说明）。"""
    order = {b: i for i, b in enumerate(grid_spec.blocks())}
    blocks_all = set(order)
    rows = []
    for block in sorted(spec_mod.TRAIN_BLOCK_SPECS,
                        key=lambda b: (order.get(b, 99), b)):
        cls = spec_mod.TRAIN_BLOCK_SPECS[block]
        names = spec_mod.TrainSpec.TOP_FIELDS if block == "@top" else cls.field_names()
        for name in names:
            fs = grid_spec.spec_of(block, name)
            if fs is None and block == "@top" and name == "out_dir":
                fs = grid_spec.spec_of(block, "out")
            if fs is not None:
                kind = fs.tag
            elif f"{block}.{name}" in blocks_all:
                kind = "【子块】"
            else:
                kind = "—"
            tp, desc = _type_and_doc(cls, name)
            rows.append((block, name, tp, kind, desc))
    _print_table("train.yaml 字段表（唯一真源 equity_selection/config/config_contract.py）", rows,
                 ["块", "字段", "类型", "可调性", "说明"])


def print_strategy_schema():
    """打印交付物 `predict.yaml` 的字段表（= 训练配置字段表的子集）。

    2026-11-11 起交付物不再有独立 schema：顶层只有 `name` / `stock_candidates` / `strategy`，
    字段级定义直接引用 训练配置的块（`equity_selection/config/config_contract.py` + `config/grid_spec.py`）。
    """
    order = {b: i for i, b in enumerate(grid_spec.blocks())}
    rows = [("name", "name", "str", "必填", "策略标识（原 strategy_id；= 训练配置的 name）")]
    for block in ("stock_candidates", "strategy"):
        cls = spec_mod.TRAIN_BLOCK_SPECS[block]
        for name in cls.field_names():
            fs = grid_spec.spec_of(block, name)
            tp, desc = _type_and_doc(cls, name)
            rows.append((block, name, tp, ("【子块】" if fs is None else fs.tag), desc))
    _print_table("predict.yaml 字段表（= train.yaml 的子集，唯一真源 equity_selection/config/config_contract.py）",
                 rows, ["块", "字段", "类型", "可调性", "说明"])
    print("\n> 交付物**不写**这些训练专用块：" + " / ".join(ss.FORBIDDEN_TOP))


def print_template_inventory() -> None:
    """打印模板文件夹清单：三份文件 + 各自 `para` 专属段（多文件形态的读者入口）。"""
    paths, problems = discover_templates()
    print(f"\n### 模板清单（{_rel(TEMPLATE_DIR)}）\n")
    print("| 方法 | 文件 | para 专属段 |")
    print("|---|---|---|")
    for method in METHODS:
        path = paths.get(method)
        if not path:
            print(f"| {method} | **缺失** | — |")
            continue
        data = yaml.safe_load(open(path, encoding="utf-8")) or {}
        para = ((data.get("strategy_equity_selection") or {}).get("para") or {})
        print(f"| {method} | {os.path.basename(path)} | {', '.join(sorted(para)) or '—'} |")
    for _kind, msg in problems:
        print(f"\n⚠️ {msg}")


def print_schema(which: str = "all") -> None:
    """打印字段表：`train` / `strategy` / `all`（缺省 all）。"""
    if which in ("train", "all"):
        print_template_inventory()
        print_adapter()
    if which in ("strategy", "all"):
        print_strategy_schema()


def run_checks(verbose=False):
    code_keys = scan_code_keys()
    summary, extra, comment_keys, loaded, tpl_problems = scan_templates()
    problems = list(tpl_problems)
    problems += check_top_level(summary) + compare(code_keys, summary, comment_keys) \
        + check_dynamic(summary, extra) + check_spec_schema()
    problems += check_method_binding(loaded) + check_common_consistency(loaded)
    problems += check_renderable({m: p for m, p, _t, _d in loaded})

    # 逐份：注释密度 / 可调性标签 / 枚举取值（报错带文件名，便于直接定位）
    seen_all = set()
    for method, _path, text, _data in loaded:
        problems += [(kind, f"{method}.yaml: {msg}")
                     for kind, msg in check_tags(text, coverage=False, collect=seen_all)]
        problems += [(kind, f"{method}.yaml: {msg}")
                     for kind, msg in check_enums(text)]
        for line_no, key in find_missing_comments(text):
            problems.append(("comment",
                             f"{method}.yaml 第 {line_no} 行字段 {key} 缺注释（每字段至少一行说明）"))
    problems += check_registry_coverage(seen_all)

    _ex_err, run_checks.pending = check_exclusivity()      # 互斥：errors 判红，pending 只告警
    problems += _ex_err

    if verbose:
        print(f"[template] 扫描代码文件 {len(SCAN_FILES)} 个；模板目录 "
              f"{_rel(TEMPLATE_DIR)}（{len(loaded)} 份）")
        for method, path, _text, _data in loaded:
            print(f"    {method:<15} {_rel(path)}")
        for block in sorted(code_keys):
            print(f"    代码 {block:<18} {len(code_keys[block]):>3} 键 | 模板 {len(summary.get(block, ())):>3} 键")
        print(f"[spec] equity_selection/config/config_contract.py 覆盖 {len(spec_mod.TRAIN_BLOCK_SPECS)} 个块；"
              f"交付物顶层块 = {list(STRATEGY_TOP)}（= 训练配置子集）")
    return problems


# --------------------------------------------------------------------------- #
# 四、自检
# --------------------------------------------------------------------------- #
def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def self_test(verbose=False):
    """校验器自身逻辑：注入四种故障，确认都能被识别。"""
    code = {"stock_candidates": {"boards", "top_n"}}
    tmpl = {"stock_candidates": {"boards"}}
    probs = compare(code, tmpl, set())
    _assert(any(p[0] == "code_only" and "stock_candidates.top_n" in p[1] for p in probs),
            "新增字段漏写模板应被识别")

    code2 = {"stock_candidates": {"boards"}}
    tmpl2 = {"stock_candidates": {"boards", "top_n"}}
    probs = compare(code2, tmpl2, set())
    _assert(any(p[0] == "tmpl_only" and "stock_candidates.top_n" in p[1] for p in probs),
            "模板过期字段应被识别")

    text = "stock_candidates:\n  boards: x\n"
    bad = find_missing_comments(text)
    _assert(len(bad) == 2, f"缺注释应被识别（期望 2 个，实际 {bad}）")
    ok = "# 说明\nstock_candidates:\n  # 说明\n  preset: x\n"
    _assert(find_missing_comments(ok) == [], "有注释时不应报错")

    summary = {"strategy_timings.items": {"enabled"}}
    extra = {"timing_params": {"no_such_signal": {"x"}}, "timing_signals": [], "grid_item_keys": {}}
    probs = check_dynamic(summary, extra)
    _assert(any(p[0] == "timings" for p in probs), "timings 未知信号应被识别")

    probs = check_top_level({"@top": {"name", "unknown_block"}})
    _assert(any(p[0] == "top" for p in probs), "顶层未知键应被识别")

    # 文件夹形态（2026-11-12）：文件名/method 不一致、para 越界、公共块漂移、顶层 timings 反射
    own = {"strategy_equity_selection": {"method": "earnings_trend",
                                         "para": {"events": {}, "rank": {}, "confirm": {},
                                                  "cash": {}, "pyramid": {}, "vol_target": 0.0}}}
    probs = check_method_binding([("multifactor", os.path.join(TEMPLATE_DIR, "multifactor.yaml"),
                                   "", own)])
    _assert(any("与文件名不一致" in m for _, m in probs), "文件名与 method 声明不一致应被识别")
    _assert(any("专属子块" in m for _, m in probs), "para 缺本方法专属子块应被识别")

    stray = {"strategy_equity_selection": {"method": "index", "para": {"index": {}, "events": {}}}}
    probs = check_method_binding([("index", os.path.join(TEMPLATE_DIR, "index.yaml"), "", stray)])
    _assert(any("不可用的键" in m for _, m in probs), "para 出现别的方法专属键应被识别")

    base = {"stock_candidates": {"market": 1, "boards": 2},
            "strategy_equity_selection": {"method": "multifactor", "para": {}, "n_holdings": 10}}
    drift = {"stock_candidates": {"market": 1},
             "strategy_equity_selection": {"method": "index", "para": {}, "n_holdings": 10}}
    probs = check_common_consistency([("multifactor", "a.yaml", "", base),
                                      ("index", "b.yaml", "", drift)])
    _assert(any("与 multifactor.yaml 不一致" in m for _, m in probs),
            "三份公共块漂移应被识别")

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as _f:
        _f.write("strategy_timings:\n  # 档位\n  items:\n    # 档位\n"
                 "    - enabled: true\n      signal: composite\n      params: {a: 1}\n")
        _tmp = _f.name
    try:
        _s, _e, _t = scan_template(_tmp)
        _assert(_e.get("timing_params", {}).get("composite") == {"a"},
                "顶层 strategy_timings.items 的 params 反射应生效（旧 strategy.timings 已下线）")
    finally:
        os.remove(_tmp)

    # 阈值表真身（config/，2026-11-03 分阶段结构）：真实文件必须全绿；
    # 缺档/写数组/缺步骤键/旧顶层键都要能识别
    probs = _check_criteria_tables()
    _assert(probs == [], f"config 训练侧参数表不应报错，实际：{probs[:2]}")
    full = _params.train()
    bad = copy.deepcopy(full)
    bad["s3_single_filter"]["step1_ic"]["by_freq"].pop("weekly")
    probs = _check_criteria_tables(bad)
    _assert(any("缺 weekly 档" in m for _, m in probs), "缺频率档应被识别")
    bad2 = copy.deepcopy(full)
    bad2["s3_single_filter"]["step1_ic"]["by_freq"]["weekly"]["ic_abs"] = [0.02, 0.03]
    probs = _check_criteria_tables(bad2)
    _assert(any("非数值" in m for _, m in probs), "阈值写数组应被识别")
    bad3 = copy.deepcopy(full)
    bad3["s4_group_filter"]["step4_fama_macbeth"].pop("min_resid_ratio")
    probs = _check_criteria_tables(bad3)
    _assert(any("step4_fama_macbeth 缺键" in m for _, m in probs), "步骤块缺键应被识别")
    # 旧换手门槛键（2026-11-03 整体下线）：写回来必须判红，不做双键兼容
    bad4 = copy.deepcopy(full)
    bad4["s3_single_filter"]["step1_ic"]["max_turnover"] = 0.5
    probs = _check_criteria_tables(bad4)
    _assert(any("max_turnover" in m for _, m in probs), "旧 max_turnover 键应被识别")
    bad5 = copy.deepcopy(full)
    bad5["s3_single_filter"]["step1_ic"]["by_freq"]["daily"].pop("signal_ar1_min")
    probs = _check_criteria_tables(bad5)
    _assert(any("signal_ar1_min" in m for _, m in probs), "缺 signal_ar1_min 应被识别")
    # 旧顶层键：装载层 fail-fast，校验器也必须判红（不做双键兼容）
    legacy = copy.deepcopy(full)
    legacy["screen"] = {"common": {}}
    probs = _check_criteria_tables(legacy)
    _assert(any("未知顶层键 screen" in m for _, m in probs), "旧顶层键 screen 应被识别")

    probs = compare({"strategy_equity_selection.select": {"rank_by", "unknown_key"}},
                    {"strategy_equity_selection.select": {"rank_by"}}, set())
    _assert(any(p[0] == "code_only" and "strategy_equity_selection.select.unknown_key" in p[1] for p in probs),
            "strategy_equity_selection.select 子块新增键应被识别")

    # 字段互斥：config 与模板同名的「新」重复必须判红；已登记的待迁移项只告警
    _e, _p = check_exclusivity({"bogus": {"delist_recovery": 1}})
    _assert(any("delist_recovery" in m for _, m in _e), "config 与模板同名键应被判红")
    _saved = set(EXCLUSIVE_PENDING)
    EXCLUSIVE_PENDING.add("delist_recovery")     # 临时登记，验证「待迁移只告警」分支
    try:
        _e2, _p2 = check_exclusivity({"bogus": {"delist_recovery": 1}})
        _assert(not _e2 and any("delist_recovery" in m for _, m in _p2),
                "待迁移的重复只应告警、不该判红")
    finally:
        EXCLUSIVE_PENDING.clear()
        EXCLUSIVE_PENDING.update(_saved)

    # 可调性标签：缺失 / 与注册表不一致 / 标签写在说明之前 三类故障必须能识别
    bad_tag = ("stock_candidates:\n"
               "  # 没写标签\n"
               "  exclude_new_days: 60\n")
    probs = check_tags(bad_tag)
    _assert(any(p[0] == "tag" and "缺可调性标签" in p[1] for p in probs), "缺标签应被识别")

    wrong_tag = ("strategy_equity_selection:\n"
                 "  para:\n"
                 "    composite:\n"
                 "      # 配权方案。【不可调参】。取值：equal\n"
                 "      weight_schema: equal\n")
    probs = check_tags(wrong_tag)
    _assert(any(p[0] == "tag" and "不一致" in p[1] for p in probs), "标签与 kind 不一致应被识别")

    tag_first = ("stock_candidates:\n"
                 "  # 【不可调参】。取值：YYYYMMDD\n"
                 "  start: \"20100104\"\n")
    probs = check_tags(tag_first)
    _assert(any(p[0] == "tag" and "先写这个字段" in p[1] for p in probs), "标签写在说明之前应被识别")

    # 枚举校验：缺「取值」行 / 与代码常量不一致 两类故障必须能识别；顺序不同但集合相同应通过
    probs = check_enums("stock_candidates:\n"
                        "  # 板块池集合。【集合】。取值：\n"
                        "  boards: [main, gem]\n")
    _assert(any(p[0] == "enum" and "缺「取值：" in p[1] for p in probs), "缺取值行应被识别")

    # 合法：各市场板块短名全列（顺序无关）
    _all = " / ".join(reversed(tuple(board_mod.SHORT_BOARDS)))
    probs = check_enums("stock_candidates:\n"
                        "  # 板块池集合。【集合】。取值：" + _all + "\n"
                        "  boards: [main, gem]\n")
    _assert(not [p for p in probs if "boards" in p[1]], "顺序不同但集合相同应通过")

    # 非法：多写一个不在代码枚举里的值（hs300 不是板块，是旧「指数」写法）
    probs = check_enums("stock_candidates:\n"
                        "  # 板块池集合。【集合】。取值：" + _all + " / hs300\n"
                        "  boards: [main, gem]\n")
    _assert(any(p[0] == "enum" and "hs300" in p[1] for p in probs), "多写取值应被识别")

    # 市场枚举：写非 cn/us/hk 的值必须识别
    probs = check_enums("stock_candidates:\n"
                        "  # 市场。【不可调参】。取值：cn / us / hk / jp\n"
                        "  market: cn\n")
    _assert(any(p[0] == "enum" and "jp" in p[1] for p in probs), "market 非法取值应被识别")

    # 具名契约校验：缺字段 / 多字段 / 多块 / 必填常量不一致 四类故障必须能识别
    probs = compare_block_fields("strategy", {"n_holdings", "bogus"}, {"n_holdings"},
                                 {"strategy_equity_selection.stop_loss"}, spec_mod.StrategyEquitySelectionSpec)
    _assert(any("bogus" in m for _, m in probs), "dataclass 多出字段应被识别")
    probs = compare_block_fields("strategy", {"n_holdings"}, {"n_holdings", "position_cap"},
                                 {"strategy_equity_selection.stop_loss"}, spec_mod.StrategyEquitySelectionSpec)
    _assert(any("position_cap" in m for _, m in probs), "dataclass 缺字段应被识别")
    # 交付契约：顶层三块必须都在训练字段表里、且不含训练专用块
    probs = []
    for block in ("stock_candidates", "no_such_block"):
        if block not in set(grid_spec.blocks()):
            probs.append(("spec", f"交付物顶层块 {block} 不在注册表里"))
    _assert(any("no_such_block" in m for _, m in probs), "交付契约非法顶层块应被识别")
    probs = [("spec", f"交付物顶层不许出现训练专用块 {b}") for b in ("backtest",)
             if b in STRATEGY_TOP]
    _assert(probs == [], "交付契约不该含训练专用块")

    if verbose:
        print("[self-test] 全部断言通过（含阈值三表齐备 + 具名契约双向校验）")
    return True


def main():
    ap = argparse.ArgumentParser(description="train.yaml 模板 ⟷ 代码字段 同步校验 / 字段表打印")
    ap.add_argument("--verbose", action="store_true", help="打印每块字段数")
    ap.add_argument("--self-test", action="store_true", help="只跑校验器自检")
    ap.add_argument("--print-schema", nargs="?", const="all", default=None,
                    choices=("train", "strategy", "all"),
                    help="打印字段表（train / strategy / all，缺省 all）后退出")
    args = ap.parse_args()

    if args.print_schema:
        print_schema(args.print_schema)
        return 0

    try:
        self_test(verbose=args.verbose)
    except AssertionError as e:
        print(f"✗ 校验器自检失败：{e}")
        return 1
    if args.self_test:
        print("✓ 校验器自检通过")
        return 0

    problems = run_checks(verbose=args.verbose)
    _pending = getattr(run_checks, "pending", []) or []
    if _pending:
        print(f"⚠️ config 与模板仍有 {len(_pending)} 个同名字段（待迁移，暂不判红）：")
        for _, m in _pending[:12]:
            print(f"    - {m}")
        if len(_pending) > 12:
            print(f"    ... 另有 {len(_pending) - 12} 个")
    if problems:
        groups = {}
        for kind, msg in problems:
            groups.setdefault(kind, []).append(msg)
        print(f"✗ train.yaml 模板同步检查未通过：{len(problems)} 处")
        for kind, msgs in groups.items():
            print(f"  [{kind}] {len(msgs)} 处")
            for m in msgs[:12]:
                print(f"    - {m}")
            if len(msgs) > 12:
                print(f"    ... 另有 {len(msgs) - 12} 处")
        print("\n修复：改 experiment/keep/train_template/equity_selection/<method>.yaml（字段字典）或 "
              "equity_selection/config/config_contract.py / config/strategy_schema.py（具名契约）后重跑本脚本。")
        return 1
    print("✓ train.yaml 模板同步检查通过（字段覆盖 + 动态键 + 注释密度 + 可调性标签 + 枚举取值"
          " + 具名契约双向校验）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
