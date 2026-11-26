# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR:common/util/predict_file.py

predict_file：**全库唯一的 `predict.yaml` 读写校验接口**（三条策略线共用，2026-11-12 起）。

## 为什么要有这一层

仓库里只有两种配置文件语义：

| 文件 | 含义 | 谁读谁写 |
|---|---|---|
| `train.yaml` | **怎么训练**（池 / 因子 / 筛选 / 回测 / 划分 / 报告；实验目录根） | 人写，`train.py --config` 读 |
| `predict.yaml` | **训练定稿后线上怎么跑**（训练配置的参数子集；训练收尾落实验目录，人工发布到 `predict/<策略名>/`） | 训练写，`scripts/publish.py` 拷，线上读 |

三条策略线（多因子 / 财报事件 / 指数择时）的交付物**结构同构、方法不同**，因此读写校验只允许
一份实现（本模块），各线只提供两样东西：

1. **内容组装**（`build_predict(...)`，落实验目录根）；
2. **方法级校验器**（注册到 `_METHODS`，检查该方法的专属字段是否冻结完整）。

三条线各写一套 save/load 是明令禁止的：那样「交付物能不能被线上读」迟早三处各说一套。

## 方法注册表（惰性 import，基础层不反向依赖策略层）

| method | 校验器（`模块:函数`） | 额外允许的顶层块 |
|---|---|---|
| `multifactor` | `equity_selection.multifactor.config.strategy_schema:validate_method` | — |
| `earnings_trend` | `equity_selection.earnings_event.delivery:validate_method` | `backtest`（执行口径：成交时刻/成本假设） |
| `index` | `equity_selection.index.delivery:validate_method` | — |

`importlib` 在**函数体内**解析，模块加载期不 import 任何策略层：`scripts/smoke.py` 第 19 项的
层边界（基础层 → 策略层单向禁止）仍然成立。

## 模板形态

模板是**文件夹形态**：`experiment/keep/{TEMPLATE_DIR}/{SELECTION_TEMPLATE_DIR}/<method>.yaml`
（`<method>` ∈ multifactor / earnings_trend / index，文件名即方法名）。
"""
from __future__ import annotations

import importlib
import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from common.util.io import load_yaml, save_yaml

# --------------------------------------------------------------------------- #
# 一、文件名常量（全库唯一真身）
# --------------------------------------------------------------------------- #
#: 实验训练配置（`train.py --config` 读它；实验目录根）
TRAIN_FILE = "train.yaml"
#: 训练配置模板**根目录**（`experiment/keep/train_template/`；2026-11-12 起由单文件改为文件夹形态）
TEMPLATE_DIR = "train_template"
#: 模板下的选股类子目录：按方法拆成 `<method>.yaml`，**文件名即方法名**
SELECTION_TEMPLATE_DIR = "equity_selection"
#: 策略交付物（训练收尾写实验目录根；发布到 `predict/<策略名>/` 供线上读）
PREDICT_FILE = "predict.yaml"

#: 交付物主干顶层块（顺序即落盘顺序）；方法专属的额外块见 `EXTRA_BLOCKS`
TOP_BLOCKS: Tuple[str, ...] = ("name", "stock_candidates", "strategy_equity_selection",
                               "strategy_timings")
#: 训练配置有、交付物**刻意不写**的块（写了即报错，防止把训练/审计口径带进线上）
FORBIDDEN_TOP: Tuple[str, ...] = ("out", "validation", "report")

#: 方法 → 允许的额外顶层块（除了 `TOP_BLOCKS` 之外）
EXTRA_BLOCKS: Dict[str, Tuple[str, ...]] = {"earnings_trend": ("backtest",)}

#: 方法 → 方法级校验器（`模块:函数`）；`register_method()` 可覆盖或新增
_METHODS: Dict[str, str] = {
    "multifactor": "equity_selection.multifactor.config.strategy_schema:validate_method",
    "earnings_trend": "equity_selection.earnings_event.delivery:validate_method",
    "index": "equity_selection.index.delivery:validate_method",
}


def register_method(method: str, validator: str, *, extra_blocks: Sequence[str] = ()) -> None:
    """登记/覆盖一个方法的交付物校验器。

    `validator` 写成 `"包.模块:函数"`，函数签名 `(doc: dict, where: str) -> None`（不合法抛
    `SystemExit`）。**惰性 import**：登记只存字符串，不 import 策略层。
    """
    key = str(method or "").strip()
    if not key:
        raise SystemExit("[predict-file] register_method 的 method 不能为空")
    if not str(validator or "").strip():
        raise SystemExit(f"[predict-file] register_method({key!r}) 缺校验器（写法 模块:函数）")
    _METHODS[key] = str(validator)
    if extra_blocks:
        EXTRA_BLOCKS[key] = tuple(str(b) for b in extra_blocks)


def methods() -> Tuple[str, ...]:
    """已登记的方法名（报错文案与字段表用它，不抄第二份名单）。"""
    return tuple(sorted(_METHODS))


# --------------------------------------------------------------------------- #
# 二、校验
# --------------------------------------------------------------------------- #
def method_of(doc: Mapping[str, Any]) -> str:
    """取 `strategy_equity_selection.method`（缺省空串；合法性由 `validate_predict` 判）。"""
    block = (doc or {}).get("strategy_equity_selection")
    if not isinstance(block, Mapping):
        return ""
    return str(block.get("method") or "").strip()


def allowed_top(method: str) -> Tuple[str, ...]:
    """该方法允许的顶层块（主干 + 额外块）。"""
    return tuple(TOP_BLOCKS) + tuple(EXTRA_BLOCKS.get(str(method or ""), ()))


def _validator_of(method: str) -> Any:
    """按方法名惰性 import 校验器；未登记 → `SystemExit`（不静默跳过）。"""
    spec = _METHODS.get(str(method or ""))
    if not spec:
        raise SystemExit(
            f"[predict-file] 交付物 method={method!r} 未登记校验器：可选 {list(methods())}\n"
            f"  新增一条线：common.util.predict_file.register_method(method, '模块:函数')")
    mod_name, _, fn_name = spec.partition(":")
    if not mod_name or not fn_name:
        raise SystemExit(f"[predict-file] 校验器写法必须是 '模块:函数'，登记的是 {spec!r}")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name, None)
    if fn is None:
        raise SystemExit(f"[predict-file] {mod_name} 里没有校验函数 {fn_name}（登记表与代码不一致）")
    return fn


def validate_predict(doc: Any, where: str = "") -> Dict[str, Any]:
    """校验交付物结构：通用外壳（本模块）+ 方法级（各线校验器）。不合规即 `SystemExit`。

    外壳五件事：
      ① 顶层必须是映射；
      ② 只允许 `TOP_BLOCKS` + 该方法的 `EXTRA_BLOCKS`（`out` / `validation` / `report` 写了即报错）；
      ③ `name` 非空（= 策略标识，同时是 `predict/<名>/` 目录名）；
      ④ `strategy_equity_selection.method` 必填且已登记校验器；
      ⑤ `stock_candidates` 必须是非空映射（**候选域是推理必需项**：线上只在它的当日成员里选股；
         `method: index` 也要写 `start/end` 作时间轴）。"有没有声明"在这里判，
         "声明得对不对"（板块/门槛/index 只允许 start/end）由各线校验器判。

    方法级：池口径 / 因子冻结 / 事件与确认参数 / 择时档位等**由各线自己判**（同一份注册表分派）。
    """
    path = where or "<predict>"
    if not isinstance(doc, Mapping):
        raise SystemExit(f"[predict-file] {path} 顶层必须是映射，得到 {type(doc).__name__}")
    payload = dict(doc)

    bad = [key_name for key_name in FORBIDDEN_TOP if key_name in payload]
    if bad:
        raise SystemExit(
            f"[predict-file] {path} 出现训练专用块 {bad}：交付物只写推理要照着重算的参数\n"
            f"  （合法顶层 = {list(TOP_BLOCKS)}；回测/划分/报告口径看实验 doc/ 与 result/）")

    block = payload.get("stock_candidates")
    if not isinstance(block, Mapping) or not block:
        raise SystemExit(
            f"[predict-file] {path} 缺 stock_candidates（或为空）：候选域是推理必需项。\n"
            f"  线上只在它的**当日成员**里选股（逐日 PIT，条件取 t-1），不写就无法约束选股范围。\n"
            f"  重出交付物：python train.py --config <实验>/train.yaml"
            f" → python scripts/publish.py <实验目录>")

    method = method_of(payload)
    if not method:
        raise SystemExit(
            f"[predict-file] {path} 缺 strategy_equity_selection.method"
            f"（可选 {list(methods())}）")
    allowed = allowed_top(method)
    unknown = [key_name for key_name in payload if key_name not in allowed]
    if unknown:
        raise SystemExit(
            f"[predict-file] {path} 未知顶层键 {unknown}（method={method!r} 允许 {list(allowed)}）")

    name = str(payload.get("name") or "").strip()
    if not name:
        raise SystemExit(f"[predict-file] {path} 缺 name（策略标识；同时是 predict/<名>/ 目录名）")

    _validator_of(method)(payload, path)
    return payload


# --------------------------------------------------------------------------- #
# 四、外壳小件（三条策略线共用，避免各写一份）
# --------------------------------------------------------------------------- #
def predict_path_of(exp_dir: str) -> str:
    """`<实验目录>/predict.yaml` 的**唯一拼法**（`equity_selection.io.RunPaths.predict_path` 委托本函数）。

    `exp_dir` 为空时退回裸文件名（相对当前工作目录）——与 `RunPaths` 的缺省口径一致。
    """
    doc_dict = str(exp_dir or "")
    return os.path.join(doc_dict, PREDICT_FILE) if doc_dict else PREDICT_FILE


def require_name(name: Any, *, tag: str, what: str = "配置") -> str:
    """交付物 `name` 非空守卫（返回去空白后的名字）；空则 `SystemExit`。

    `tag` 是日志前缀（`et-delivery` / `index-delivery` …），`what` 说明来源物是什么
    （「训练配置」/「研究视图」），文案由调用方定，本函数只保证「缺 name 的说法只有一套」。
    """
    value = str(name or "").strip()
    if not value:
        raise SystemExit(f"[{tag}] {what}缺 name：交付物无法确定策略标识与目录名")
    return value


def timings_items_check(items: Sequence[Any], *, tag: str, where: str = "",
                        grid_note: str = "训练期网格",
                        fix: str = "写死成 **一档** 再重跑本入口即可") -> None:
    """`strategy_timings.items` 的交付物级校验（三条线同一套判据）。

    两件事：

      ① 空列表 → `SystemExit`（线上不知道择时怎么给仓位）；
      ② 启用档 >1 → **告警**（训练期网格的中间产物，线上无法执行），不阻断。

    `grid_note` / `fix` 只影响告警措辞（各线对「多档从哪来」的说法不同），判据与阈值不变。
    """
    path = where or "<predict>"
    items = list(items or [])
    if not items:
        raise SystemExit(
            f"[{tag}] {path} 的 strategy_timings.items 为空："
            "线上不知道择时怎么给仓位（不择时写 - {enabled: false}）")
    enabled = [i for i in items if isinstance(i, dict) and i.get("enabled")]
    if len(enabled) > 1:
        print(f"[{tag}] ⚠️ {path} 有 {len(enabled)} 个启用择时档（{grid_note}）："
              f"线上无法直接执行，定稿时{fix}", flush=True)


# --------------------------------------------------------------------------- #
# 五、读写（全库唯一实现）
# --------------------------------------------------------------------------- #
def _default_header(path: str, method: str) -> str:
    """交付物文件头：出处 + 重建/发布命令（人打开文件即可知道它从哪来、往哪去）。"""
    exp = os.path.dirname(os.path.abspath(str(path)))
    return (
        f"策略交付物（训练产物）—— 结构 = {TRAIN_FILE} 的参数子集，只含推理需要的字段。\n"
        f"method: {method}；训练目录：{exp}\n"
        f"重建：python train.py --config <实验>/{TRAIN_FILE}\n"
        f"发布：python scripts/publish.py <实验目录>（拷到 predict/<策略名>/{PREDICT_FILE}）\n"
        f"回测口径 / 训练区间 / 成本等审计信息见实验 doc/*.html 与 result/。"
    )


def save_predict(record: Mapping[str, Any], path: str, header: Optional[str] = None) -> str:
    """校验后落盘 `predict.yaml`（键序保持写入顺序，中文不转义）。返回绝对路径。

    唯二写出点：训练收尾（三条线各自 `build_predict`）与迁移工具；**训练不再自动拷贝**到
    `predict/`——上线拷贝由 `scripts/publish.py` 一个人做（用户可自行核对后再放）。
    """
    payload = validate_predict(record, str(path))
    return save_yaml(payload, path, header=header or _default_header(path, method_of(payload)))


def load_predict(path: str, *, deep: bool = True) -> dict:
    """读交付物 YAML（唯一读取点）：外壳校验（`deep=True` 时含方法级校验）。

    `deep=False` 只做文件级读取，供「只想看顶层块」的工具使用。
    """
    if not os.path.exists(path):
        raise SystemExit(
            f"[predict-file] 交付物不存在: {path}\n"
            f"  训练产出：python train.py --config <实验>/{TRAIN_FILE}"
            f"（训练收尾写 <实验>/{PREDICT_FILE}）\n"
            f"  上线拷贝：python scripts/publish.py <实验目录>")
    try:
        raw = load_yaml(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[predict-file] 交付物不可读/非法 YAML：{path}（{exc}）") from exc
    if not deep:
        return dict(raw)
    return validate_predict(raw, path)


__all__ = [
    "TRAIN_FILE", "TEMPLATE_DIR", "SELECTION_TEMPLATE_DIR", "PREDICT_FILE",
    "TOP_BLOCKS", "FORBIDDEN_TOP", "EXTRA_BLOCKS",
    "register_method", "methods", "method_of", "allowed_top",
    "validate_predict", "save_predict", "load_predict",
    "predict_path_of", "require_name", "timings_items_check",
]
