# -*- coding: utf-8 -*-
"""train_loader：**一份 `train.yaml` 的唯一解析入口**（三条策略线共用）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR:equity_selection/config/train_loader.py

## 一句话

YAML 文本 → `TrainSpec`（6 个具名块对象），只做「块拆分 + 字段可调性 + 择时档位 +
未知键护栏」；**方法专属语义校验与缺省值由 `hooks.MethodHooks` 注入**（见该模块）。

## 为什么收敛到这里（2026-11-12）

以前同一份配置被解释两次：多因子/大盘走 `TrainSpec`（具名 dataclass），财报走自建的
dict + 缺省深合并 + 自己的未知键校验。结果是「一个字段两套校验」，且财报线的缺省值
从不出现在任何字段表里。现在只有一条路径：

```python
from equity_selection.config.train_loader import load_train_spec
spec = load_train_spec(path)                      # 通用（＝不注入缺省、不校验方法）
spec = load_train_spec(path, hooks=MY_HOOKS)      # 某条线（缺省值 + 方法校验 + 池解析）
```

## 三种「列表」的语义（字段可调性真身 `grid_spec.py`）

标量 = 固定；`set` 字段的列表是**一个集合**；`scalar` 字段的列表是**同质网格**（回测内部展开）。
`stock_candidates` 与 `strategy_equity_selection.para.*` 的非 homo 字段写数组直接报错
（`grid_spec.assert_single_blocks`）——一次配置只跑一套口径，要 A/B 请复制实验目录。

## 缺省值合并与 `_present`

`hooks.defaults` 在**字段可调性校验之前**深合并进原始 YAML，因此：

· 合并进来的键算「已写」（`SpecBlock._present` 含它），下游 `block["k"]` / `block.k` 都能取到；
· 不传 `defaults` 的线（多因子 / 大盘）行为与改造前逐字一致；
· 「YAML 里没写」与「写了 null」的区别只对**未在 defaults 里出现的键**成立
  （`preprocess` 三态 / `filters` 三态依赖这一点，所以默认树里不要放这类哨兵键）。

## 集合级公共配置（2026-11-23）

主题目录下的 `common.yaml` 用**固定名**、由本文件按「训练配置的上一级目录」**固定读取**：
`validation` 整块 + `backtest` 的 `cost` / `benchmark_pool` / `primary_benchmark`。
两处同名一律报错（不做「以哪边为准」的兜底）；文件不存在则沿用 `train.yaml` 自带块。
`holdout` 段**不读**——训练链路不认识终测折几何，它只由 `s6_backtest/holdout.py` 读取。
"""
from __future__ import annotations

import os
import sys
from typing import Any, Mapping, Sequence, Tuple

import yaml

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util.io import load_yaml  # noqa: E402,F401  （对调用方转出，保持单一入口）
from common.util import strategy_method  # noqa: E402
from equity_selection.config import grid_spec  # noqa: E402
from equity_selection.config.hooks import GENERIC, MethodHooks  # noqa: E402
from equity_selection.config.config_contract import TrainSpec  # noqa: E402

# --------------------------------------------------------------------------- #
# 零、集合级公共配置（2026-11-23）
# --------------------------------------------------------------------------- #
#: 公共配置的**固定文件名**：代码按「训练配置的上一级目录」固定查找（不做隐式兜底）。
COMMON_YAML_NAME = "common.yaml"
#: 公共配置允许的段：`validation` / `backtest` 被训练配置继承；`holdout` 只被终测链路读。
COMMON_SECTIONS = ("validation", "backtest", "holdout")
#: `backtest` 里被公共化的键；其余键（timing_bench / position_mode / fill_at / stop_loss …）
#: 按实验不同，仍写在各实验 `train.yaml`。
COMMON_BACKTEST_KEYS = ("cost", "benchmark_pool", "primary_benchmark")


def common_yaml_of(config_path: str) -> str:
    """训练配置**上一级目录**下的公共配置文件路径；不存在返回空串。

    固定名 + 固定位置：`experiment/keep/<主题>/common.yaml` 服务该主题下所有实验；
    模板目录与其他主题没有该文件，各自沿用 `train.yaml` 自带的块（行为与改造前一致）。
    """
    if not config_path:
        return ""
    folder = os.path.dirname(os.path.abspath(str(config_path)))
    candidate = os.path.join(os.path.dirname(folder), COMMON_YAML_NAME)
    return candidate if os.path.isfile(candidate) else ""


def load_common_config(config_path: str) -> dict:
    """读并**严格校验**集合级公共配置（不存在 → 空 dict）。

    只允许 `validation` / `backtest` / `holdout` 三段：`stock_candidates` 因实验而异，
    写公共文件里会导致所有实验共用同一池；`backtest` 只允许公共三键（成本 / 基准池 / 主基准）。
    任何多余段/键直接报错——静默忽略会让「改了公共文件却没生效」看不出来。
    """
    path = common_yaml_of(config_path)
    if not path:
        return {}
    doc = load_yaml(path)
    if not isinstance(doc, dict):
        raise SystemExit(f"[config] {path} 顶层必须是映射，得到 {type(doc).__name__}")
    unknown = [key_name for key_name in doc if key_name not in COMMON_SECTIONS]
    if unknown:
        raise SystemExit(
            f"[config] {path} 出现未知段 {unknown}；公共配置只允许 {list(COMMON_SECTIONS)}\n"
            "  · `stock_candidates` 因实验而异（不同池与起止），写在各实验 train.yaml；\n"
            "  · `backtest` 其余键（timing_bench / position_mode / fill_at / stop_loss …）同理。")
    backtest = doc.get("backtest") or {}
    if not isinstance(backtest, dict):
        raise SystemExit(f"[config] {path} 的 backtest 必须是映射，得到 {type(backtest).__name__}")
    bad = [key_name for key_name in backtest if key_name not in COMMON_BACKTEST_KEYS]
    if bad:
        raise SystemExit(
            f"[config] {path} 的 backtest 只允许公共三键 {list(COMMON_BACKTEST_KEYS)}；"
            f"多出 {bad}——这些键按实验不同，请写在各自 train.yaml")
    return doc


def apply_common_config(config_dict: dict, path: str = "") -> dict:
    """把集合级公共配置合并进训练配置。

    规则（**两处同名一律报错**，不做「以哪边为准」的兜底）：
      · `validation` 整块从公共配置取，实验文件里**不得**再写；
      · `backtest` 只取公共三键（`cost` / `benchmark_pool` / `primary_benchmark`），
        实验文件里只写其余键；
      · `holdout` **不合并**——训练链路不认识它（结构上保证训练拿不到终测折几何），
        由 `s6_backtest/holdout.py` 直接读同一份公共配置。
    """
    common = load_common_config(path)
    if not common:
        return config_dict
    where = common_yaml_of(path)
    out = dict(config_dict)
    inherited = []
    if "validation" in common:
        if "validation" in out:
            raise SystemExit(
                f"{path}: `validation` 同时出现在本文件与公共配置 {where}\n"
                "  公共块只有一处真身：删掉本文件里的 validation（要改折几何请改公共配置）")
        out["validation"] = dict(common["validation"] or {})
        inherited.append("validation")
    if "backtest" in common:
        local_bt = dict(out.get("backtest") or {})
        dup = [key_name for key_name in COMMON_BACKTEST_KEYS if key_name in local_bt]
        if dup:
            raise SystemExit(
                f"{path}: backtest 的 {dup} 同时出现在本文件与公共配置 {where}\n"
                "  公共键只有一处真身：删掉本文件里的这些键")
        merged = dict(common["backtest"] or {})
        merged.update(local_bt)
        out["backtest"] = merged
        inherited.append("backtest")
    if inherited:
        print(f"[config] 继承公共配置 {os.path.relpath(where)}：{' / '.join(inherited)}", flush=True)
    return out


def snapshot_common_yaml(config_path: str, snapshot_root: str) -> str:
    """把集合级公共配置拷进 `<实验>/config_snapshot/`（继承值必须可复现）。

    返回落盘路径；没有公共配置或快照目录不存在时返回空串（不报错——快照是旁路留痕）。
    """
    source = common_yaml_of(config_path)
    if not source or not snapshot_root or not os.path.isdir(snapshot_root):
        return ""
    import shutil

    target = os.path.join(str(snapshot_root), COMMON_YAML_NAME)
    try:
        shutil.copy2(source, target)
    except OSError as exc:
        print(f"[config] ⚠️ 公共配置快照失败（不影响运行）：{exc}", flush=True)
        return ""
    return target

# --------------------------------------------------------------------------- #
# 一、读取 + 归一
# --------------------------------------------------------------------------- #
def _deep_merge(base: Mapping | None, override: Mapping | None) -> dict:
    """递归合并：`override` 覆盖 `base`（dict 逐键递归，其它值直接替换）。"""
    out = dict(base or {})
    for key_name, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(out.get(key_name), Mapping):
            out[key_name] = _deep_merge(out[key_name], value)
        else:
            out[key_name] = value
    return out


def apply_overrides(config_dict: dict, overrides: Sequence[str] | None) -> dict:
    """`a.b=1` 形式的临时改参（值走 YAML 解析，因此支持列表/字典）。"""
    for item in overrides or ():
        key, sep, value = str(item).partition("=")
        if not sep:
            raise SystemExit(f"[config] --set 需要 key=value 形式: {item!r}")
        node, parts = config_dict, key.strip().split(".")
        for path_text in parts[:-1]:
            node = node.setdefault(path_text, {})
        node[parts[-1]] = yaml.safe_load(value)
    return config_dict


def _validate_blocks(path: str, blocks: Mapping[str, dict]) -> None:
    """用 `grid_spec` 注册表校验各块字段名（未知字段硬报错，不静默忽略）。"""
    for block in ("stock_candidates", "strategy_equity_selection", "strategy_timings",
                  "backtest", "validation", "report"):
        config_dict = blocks.get(block) or {}
        if not isinstance(config_dict, dict):
            raise SystemExit(f"{path} 的 {block} 块必须是映射，得到 {type(config_dict).__name__}")
        try:
            grid_spec.expand_block(config_dict, block)          # 字段名/取值类型校验（含子块递归）
        except SystemExit as e:
            raise SystemExit(f"{path}: {e}") from None
    # 只有同质网格：池块与选股四块的非 homo 字段不许写数组（异质变体已删除）
    grid_spec.assert_single_blocks(blocks, path)


# --------------------------------------------------------------------------- #
# 二、解析：YAML dict → 6 块 dict（校验全在原始 dict 上完成）
# --------------------------------------------------------------------------- #
def parse_config_blocks(config_dict: dict, path: str = "",
                        hooks: MethodHooks | None = None, *,
                        window: str = "train") -> Tuple[dict, Any]:
    """已读入的 YAML dict → `(6 块 dict, 候选池对象)`，并跑完整校验。

    `train.yaml`（训练配置）与 `predict.yaml`（交付物）**共用这一份校验**：
    交付物只是同一套字段的子集（去掉 out / backtest / validation / report），
    因此不需要第二套 schema 真身。

    返回的块字典形状**只有一种**：`strategy_equity_selection` 内嵌 `para`
    （`cfg["strategy_equity_selection"]["para"]["single_filter"]`），不提供扁平视图。

    `window` 决定 `stock_candidates` 的时间轴校验强度（2026-11-18 起必须显式传）：
    `train` = `start` 与 `end` **都必填**；`predict` = 只冻结 `start`、**禁止**写 `end`
    （交付物 `predict.yaml` 走 `strategy_schema.validate_method` → `window="predict"`）。
    """
    from timings import block as timing_block

    hk = hooks or GENERIC
    where = path or "<config>"
    if not isinstance(config_dict, Mapping):
        raise SystemExit(f"{where} 顶层必须是映射，得到 {type(config_dict).__name__}")

    # 缺省值：合并后再校验（合并进来的键算「已写」，见模块 docstring）
    if hk.defaults:
        config_dict = _deep_merge(hk.defaults, config_dict)
    else:
        config_dict = dict(config_dict)

    # 顶层只认「name / out + 6 个步骤块」
    top_blocks = tuple(b for b in grid_spec.blocks() if "." not in b and b != "@top")
    allowed_top = ("name", "out") + top_blocks
    unknown_top = [key_name for key_name in config_dict if key_name not in allowed_top]
    if unknown_top:
        raise SystemExit(
            f"{where} 未知顶层块 {unknown_top}；合法块 = {list(top_blocks)}"
            f"（块名即步骤名，另加 name / out；方法专属字段写在 "
            f"strategy_equity_selection.para 之下）")

    sel_cfg = dict(config_dict.get("strategy_equity_selection") or {})
    # 字段边界（method / 公共字段 / para 互斥）的唯一真身 = util/strategy_method.py
    method = strategy_method.validate_block(sel_cfg, where)
    if hk.expect_method and method != hk.expect_method:
        raise SystemExit(
            f"{where} 的 strategy_equity_selection.method={method!r}：本入口只跑 "
            f"method={hk.expect_method!r}，请改 method 或换入口")
    para = dict(sel_cfg.get(strategy_method.PARA) or {})
    timing_items = timing_block.items_of(dict(config_dict.get("strategy_timings") or {}), where)

    blocks = {
        "stock_candidates": dict(config_dict.get("stock_candidates") or {}),
        "strategy_equity_selection": sel_cfg,
        "strategy_timings": dict(config_dict.get("strategy_timings") or {}),
        "backtest": dict(config_dict.get("backtest") or {}),
        "validation": dict(config_dict.get("validation") or {}),
        "report": dict(config_dict.get("report") or {}),
    }
    _validate_blocks(where, blocks)

    # 候选域：**先分型再解析**（2026-11-18 用户口径，唯一实现 `config/stock_candidates.py`）。
    #   kind: index → 买一条标的（官方/自建指数）：本块 = 标的 + 时间轴，不建池；
    #   kind: pool  → 选一个集合：展开成池块后交方法 hook 解析。
    from equity_selection.config.pool_ref import expand_pool_ref
    from equity_selection.config.stock_candidates import is_index as _is_index_block
    from equity_selection.config.stock_candidates import resolve as resolve_stock_candidates
    from equity_candidates import EquityCandidates

    blocks["stock_candidates"] = resolve_stock_candidates(
        blocks["stock_candidates"], method=method, where=where, window=window)
    if _is_index_block(blocks["stock_candidates"]):
        # 指数线：`stock_candidates.collection` 就是「要买的那条标的」，没有候选域可解析。
        print(f"[stock_candidates] 指数线：collection={blocks['stock_candidates']['collection']}"
              f"（{blocks['stock_candidates'].get('start')}~"
              f"{blocks['stock_candidates'].get('end')}）", flush=True)
        candidates = None
    else:
        blocks["stock_candidates"] = expand_pool_ref(blocks["stock_candidates"], where)
        parse_pool = hk.parse_pool or (
            lambda pool_cfg, w, m: EquityCandidates().parser.parse(pool_cfg, where=w))
        candidates = parse_pool(blocks["stock_candidates"], where, method)

    # 方法专属 para 语义校验（多因子四块 / 财报 events+confirm / 大盘 key 白名单…）
    if hk.validate_para is not None:
        hk.validate_para(para, where, method)
    # 择时块：档位上限 + 信号注册表 + 基准白名单（因子市场/依赖由各线在拿到 market 后再校验）
    timing_block.validate(timing_items, where=where)
    return blocks, candidates


def normalize_config(config_dict: Mapping, path: str = "<config>", *, out: str = "",
                     hooks: MethodHooks | None = None,
                     default_name: str = "", window: str = "train") -> TrainSpec:
    """**内存 dict → `TrainSpec`**（无 I/O 半边；训练配置与交付物校验共用）。

    与 `load_train_spec` 的区别只有「不读文件」：调用方已把 YAML 读进内存时
    （交付物 `predict.yaml` 的校验、`--set` 改参后的复解析）走这里，避免落临时文件。
    """
    blocks, candidates = parse_config_blocks(dict(config_dict), path, hooks, window=window)
    name = config_dict.get("name")
    spec = TrainSpec.from_dict(
        blocks,
        name=str(name if name is not None else (default_name or _default_name(path))),
        out_dir=str(out or config_dict.get("out") or ""),
    )
    spec.candidates = candidates
    spec.yaml_path = str(path or "")
    return spec


def load_train_spec(path: str, *, out: str = "", overrides: Sequence[str] | None = None,
                        hooks: MethodHooks | None = None) -> TrainSpec:
    """YAML → `TrainSpec`（**一份配置的全部输入**，三条线共用）。

    · `out`：覆盖 YAML 的 `out`（结果目录），空 = 用 YAML 的值；
    · `overrides`：`a.b=1` 形式的临时改参；
    · `hooks`：方法适配包（缺省值 / 方法校验 / 池解析），见 `hooks.MethodHooks`。
    """
    if not os.path.exists(path):
        raise SystemExit(f"[config] 配置不存在: {path}")
    config_dict = load_yaml(path)
    if not isinstance(config_dict, dict):
        raise SystemExit(f"[config] {path} 顶层必须是映射，得到 {type(config_dict).__name__}")
    # 集合级公共配置（上一级目录的 common.yaml）先合并，再让 `--set` 临时改参覆盖
    config_dict = apply_common_config(config_dict, path)
    config_dict = apply_overrides(config_dict, overrides)
    return normalize_config(config_dict, path, out=out, hooks=hooks)


def _default_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


__all__ = ["load_yaml", "load_train_spec", "normalize_config", "parse_config_blocks",
           "apply_overrides", "_deep_merge",
           "COMMON_YAML_NAME", "COMMON_SECTIONS", "COMMON_BACKTEST_KEYS",
           "common_yaml_of", "load_common_config", "apply_common_config",
           "snapshot_common_yaml"]
