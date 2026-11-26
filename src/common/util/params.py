# -*- coding: utf-8 -*-
"""common.util.params：根 `config/` 参数文件的**唯一装载器**（只读，纯标准库 + PyYAML）。

## 为什么要这一层

2026-11-03 用户决议：**参与判定的写死数字不得留在 Python 里**，一律进
`config/<包名>/*.yaml`；Python 只保留合并、校验与分派逻辑。本模块就是那条
「YAML → 内存 dict」的唯一通道，包内不得各自 `yaml.safe_load`。

**例外（2026-11-13 用户决议）**：**因子公式内部口径属于「因子定义」**（如 F-Score 的 9 项构成、股息率 NaN 是否当 0 分红），写死在因子库 `src/equity_selection/multifactor/factors/formulas/`，**不进本目录**——它是定义不是阈值，改了就是换了一个因子，必须另开实验重跑筛选（原 `equity_selection/multifactor/factor_formulas.yaml` 已因此整份删除）。

## 目录约定（与 `src/` 同构）

```text
config/
├── README.md
├── equity_selection/multifactor/{train,live_ic,factor_sets,tuning}.yaml
├── validation/score.yaml                          # 三分打分权重 β（固定常量，实验不可覆盖）
├── validation/backtest/{engine,targets,cost}.yaml  # 引擎常量（含按市场分档的 margin_rate）/ 达标门槛 / 交易成本
├── timings/{gates,sets}.yaml                      # 七步门槛表 / 择时因子库
├── inference/{data_ready,lines}.yaml                # 运行门槛 / 策略实例登记表
├── benchmark/{official_index.yaml, custom/<指数名>.yaml}
└── data/{fetch,session}.yaml
```

## 路径解析（**不依赖 cwd**）

- 仓库根 = 本文件上溯四层（`src/common/util/params.py` → `src/common/` → `src/` → 仓库根）；
- 环境变量 `QUANT_CONFIG_DIR` 可整体改指向（生产/副本/临时目录）；
- 环境变量 `QUANT_CONFIG_PROFILE` **不再切换配置文件**（2026-11-13 用户决议：
  `train.dev.yaml` 已删除，`dev` 档不再放宽任何门槛）。它现在只供
  `strategy_config.is_dev_profile()` 读：小样本下把「样本不够」导致的失败降级为告警。

worktree 副本自带被检出的 `config/`，故副本里自动读副本内的表，不需要额外配置。

## 缓存

`functools.lru_cache` 以 `(绝对路径, mtime_ns)` 为键：同进程内重复读零成本，
改文件后下一次 `load` 自动重读（不必重启进程）。fork 出去的 worker 继承父进程
已装载好的**纯 dict**，不再读盘（fork 安全，也不碰 CUDA）。

## 读登记（给配置快照用）

每次 `load()` 把命中的绝对路径登记进模块级列表（含 `extends` 父文件），
`loaded_files()` 取回、`reset_loaded()` 清空。用途只有一个：
`util/config_snapshot.py` 写 `manifest.json::used_files` 时回答「本次到底读了哪几份配置」。
登记是纯字符串追加，fork 安全；子进程里新读的文件不会回传父进程（整棵树已全量备份，复现不受影响）。

## 失败模式

缺文件 / 顶层不是映射 / `extends` 指向自己 → 一律 `ConfigError` 并打印绝对路径与修复提示，
**不做静默回落**（回落会让「以为改了配置」的产物与预期不符）。
键集完整性与数值标量校验由各消费方用 `require_keys` / `numeric` 做（只有消费方知道合法键集）。
"""
from __future__ import annotations

import functools
import hashlib
import importlib.machinery
import importlib.util
import os
import sys
import types
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional

import yaml

from common.error.errors import ConfigError

#: 仓库根（`src/common/util/params.py` 上溯四层）
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

#: 整体改指向（空 = 用 `<仓库根>/config`）
CONFIG_DIR_ENV = "QUANT_CONFIG_DIR"
#: 运行档标记（空/`standard` = 正式档；`dev` = 开发期小样本体检）。
#: **不切换配置文件**（2026-11-13 起 `train.dev.yaml` 已删除）：唯一消费方是
#: `strategy_config.is_dev_profile()`，用途只有「样本不足 → 告警而不报错」。
PROFILE_ENV = "QUANT_CONFIG_PROFILE"

#: 允许的档位（非法取值直接报错，不静默回落）
PROFILES = ("standard", "dev")

#: 本进程实际读过的配置绝对路径（读登记：按首次命中顺序追加，供配置快照写 manifest）
_LOADED: List[str] = []


def config_root() -> str:
    """参数根目录的绝对路径（`QUANT_CONFIG_DIR` 优先）。"""
    raw = (os.environ.get(CONFIG_DIR_ENV) or "").strip()
    return os.path.abspath(raw) if raw else os.path.join(REPO_ROOT, "config")


def profile() -> str:
    """当前运行档（`standard` / `dev`）。未知取值直接报错，不静默回落。

    **不切换任何配置文件**（2026-11-13 起 `train.dev.yaml` 已删除）：唯一消费方是
    `strategy_config.is_dev_profile()`，用来把「小样本切不出期数」降级成告警。
    """
    profile_name = (os.environ.get(PROFILE_ENV) or "standard").strip().lower()
    if profile_name not in PROFILES:
        raise ConfigError(
            f"[params] {PROFILE_ENV}={profile_name!r} 非法：可选 {list(PROFILES)}\n"
            f"  开发期小样本请设 {PROFILE_ENV}=dev，正式实验不设该变量")
    return profile_name


@functools.lru_cache(maxsize=None)
def _read_plain(path: str, mtime_ns: int) -> Dict[str, Any]:
    """按 (路径, mtime) 缓存的原始 YAML 读取（mtime 进 key = 改文件自动失效）。"""
    with open(path, "r", encoding="utf-8") as file_handle:
        params_data = yaml.safe_load(file_handle)
    if params_data is None:
        return {}
    if not isinstance(params_data, Mapping):
        raise ConfigError(
            f"[params] {path} 顶层必须是映射（`键: 值`），得到 {type(params_data).__name__}")
    return dict(params_data)


def _merge(base: Mapping, over: Mapping) -> Dict[str, Any]:
    """递归深合并：`over` 覆盖 `base`（dict 逐键合并，其余类型整体替换）。"""
    out = dict(base)
    for k, config_value in over.items():
        if isinstance(config_value, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _merge(out[k], config_value)
        else:
            out[k] = config_value
    return out


def load(rel_path: str) -> Dict[str, Any]:
    """读 `config/<rel_path>`，支持顶层 `extends` 深合并（只允许一层，禁止自引用）。

    **不再有档位化文件名**（2026-11-13 用户决议）：原来的 `profiled=True` 会按
    `QUANT_CONFIG_PROFILE` 换成 `*.dev.yaml`，而 `train.dev.yaml` 只在季频档放宽一个
    显著度门槛——收益（少一次「小样本零通过」）远小于成本（多一份阈值文件、多一条
    继承链、`config/README` 的登记表多一行）。删除后 `dev` 档只保留
    「样本不足 → 告警」的运行时语义（`strategy_config.is_dev_profile()`）。
    """
    path = rel_path if os.path.isabs(rel_path) else os.path.join(config_root(), rel_path)
    if not os.path.exists(path):
        raise ConfigError(
            f"[params] 缺参数文件 {path}\n"
            f"  修复：确认 `config/{rel_path}` 存在。\n"
            f"  （整体换目录用环境变量 {CONFIG_DIR_ENV}）")
    _record_loaded(path)
    # 必须复制：`_read_plain` 的缓存对象不能原地 pop（否则第二次 load 拿不到 extends，
    # 会静默退化成「只读子文件自身」，`extends` 的继承链断掉）。
    params_data = dict(_read_plain(os.path.abspath(path), os.stat(path).st_mtime_ns))
    parent = params_data.pop("extends", None)
    if not parent:
        return params_data
    parent_path = str(parent).strip()
    if os.path.abspath(parent_path) == os.path.abspath(path):
        raise ConfigError(f"[params] {path} 的 extends 指向自己（禁止循环继承）")
    return _merge(load(parent_path), params_data)


#: Python 配置模块缓存：`(绝对路径, mtime_ns, size)` → module
_PY_CACHE: Dict[tuple, types.ModuleType] = {}


def load_py(rel_path: str) -> types.ModuleType:
    """按路径装载 `config/<rel_path>` 的 **Python 配置模块**（因子库专用）。

    为什么不用普通 `import`：`config/` 不在 Python 包里，没有包名可供解析。
    这里用 `SourceFileLoader` 按文件路径装载，好处是模块带 `__file__`、源码可被
    `inspect.getsource` / `linecache` 读到（能力扫描与预热推导依赖它）。

    缓存键 = `(绝对路径, mtime_ns, size)`：改文件后自动失效重载；`fork` 出的子进程
    继承已装载的模块对象（与 `load()` 的纯 dict 缓存同语义）。

    副作用控制：装载期临时置 `sys.dont_write_bytecode = True`，避免在 `config/`
    下产生 `__pycache__`（配置树会被整棵快照进实验目录，pyc 属于噪声）。
    """
    path = rel_path if os.path.isabs(rel_path) else os.path.join(config_root(), rel_path)
    if not os.path.exists(path):
        raise ConfigError(
            f"[params] 缺配置模块 {path}\n"
            f"  修复：确认 `config/{rel_path}` 存在。\n"
            f"  （整体换目录用环境变量 {CONFIG_DIR_ENV}）")
    _record_loaded(path)
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    cached = _PY_CACHE.get(key)
    if cached is not None:
        return cached
    module_name = "_quant_cfg_" + hashlib.md5(os.path.abspath(path).encode()).hexdigest()[:12]
    loader = importlib.machinery.SourceFileLoader(module_name, path)
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise ConfigError(f"[params] 无法为 {path} 建立装载规格（不是合法 Python 文件？）")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        loader.exec_module(module)
    except ConfigError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一带上路径
        raise ConfigError(
            f"[params] 装载配置模块失败 {path}：{type(exc).__name__}: {exc}") from exc
    finally:
        sys.dont_write_bytecode = previous
    sys.modules[module_name] = module
    _PY_CACHE[key] = module
    return module


def py_facts(rel_path: str) -> Dict[str, Any]:
    """装载 `config/<rel_path>` 并取模块级 `FACTS` 映射（缺失/非映射即硬失败）。"""
    module = load_py(rel_path)
    facts = getattr(module, "FACTS", None)
    if not isinstance(facts, Mapping) or not facts:
        raise ConfigError(
            f"[params] {rel_path} 必须定义非空 `FACTS = {{因子 id: FactorDecl(...)}}`，"
            f"得到 {type(facts).__name__}")
    return dict(facts)


def train(rel_path: str = "equity_selection/multifactor/train.yaml") -> Dict[str, Any]:
    """**训练侧**参数表（筛选阈值 + 训练常量）——**唯一一份**，不随 `QUANT_CONFIG_PROFILE` 切换。

    2026-11-13 用户决议：`train.dev.yaml`（只放宽季频档 `nw_t_abs` 一个键）已删除。
    `QUANT_CONFIG_PROFILE=dev` 仍可用，但只影响 `strategy_config.is_dev_profile()`
    的「样本不足 → 告警」行为，不改任何门槛。
    """
    return load(rel_path)


def live_ic(rel_path: str = "equity_selection/multifactor/live_ic.yaml") -> Dict[str, Any]:
    """**线上 IC 衰减监控阈值**（`predict/ic.py` 消费；2026-11-12 由 `predict()` 改名）。"""
    return load(rel_path)


def require_keys(block: Mapping, keys: Iterable[str], *, where: str) -> Dict[str, Any]:
    """`block` 必须**恰好**含 `keys`（缺键/多键都报错），返回浅拷贝。

    缺键 = 判定会静默用错口径，多键 = 拼错的键静默不生效，两种都必须失败。
    """
    got = set(block or {})
    want = set(keys)
    miss, extra = sorted(want - got), sorted(got - want)
    if miss or extra:
        raise ConfigError(
            f"[params] {where} 键集不齐：缺 {miss} / 多 {extra}\n"
            f"  该块必须写全 {sorted(want)}")
    return dict(block)


def numeric(block: Mapping, keys: Iterable[str], *, where: str) -> Dict[str, Any]:
    """`block` 的这些键必须是数值标量（list/dict/None/bool 一律报错）。"""
    out = {}
    for k in keys:
        config_value = block.get(k)
        if isinstance(config_value, (list, tuple, dict, set)) or config_value is None or isinstance(config_value, bool) \
                or not isinstance(config_value, (int, float)):
            raise ConfigError(
                f"[params] {where}.{k}={config_value!r} 非法：阈值/参数必须是单个数值"
                f"（阈值不做网格，数组请写在 train.yaml 的网格字段里）")
        out[k] = config_value
    return out


def source_of(rel_path: str) -> str:
    """报告/日志用的溯源串（相对仓库根的 POSIX 路径）。"""
    return f"config/{rel_path}".replace(os.sep, "/")


def _record_loaded(path: str) -> None:
    """登记一份被读到的配置（绝对路径去重；纯字符串追加，fork 安全）。"""
    full = os.path.abspath(path)
    if full not in _LOADED:
        _LOADED.append(full)


def loaded_files() -> List[str]:
    """本进程迄今 `load()` 命中的配置绝对路径（含 `extends` 父文件，按首次命中顺序）。

    唯一消费方是 `util/config_snapshot.py`：写 `manifest.json::used_files`，
    回答「本次跑真正读到了哪几份配置」。子进程里新读的文件不回传父进程。
    """
    return list(_LOADED)


def reset_loaded() -> None:
    """清空读登记（自检用；正常流程不需要清）。"""
    _LOADED.clear()


__all__ = [
    "CONFIG_DIR_ENV", "PROFILE_ENV", "PROFILES", "REPO_ROOT",
    "config_root", "profile", "load", "load_py", "py_facts", "train", "live_ic",
    "require_keys", "numeric", "source_of", "loaded_files", "reset_loaded",
]
