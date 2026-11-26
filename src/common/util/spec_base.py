# -*- coding: utf-8 -*-
"""spec_base：配置/交付契约块的**只读基类**（属性访问 + dict 读取兼容）。

为什么需要它：`train.yaml`（配置侧）与 `strategy.json`（线上交付侧）过去都是裸 dict，
打开定义看不出「里面有什么字段」。改成 dataclass 之后，每个字段都是**具体属性**
（`spec.composite.weight_schema`），但全仓已有 100+ 处 `cfg.get("k", 缺省)` / `dict(cfg)` /
`cfg.items()` 的读取代码，不能为了类型改造把它们全部重写。

本类同时满足两件事：

1. **具体字段**：子类是 `@dataclass(frozen=True)`，字段即属性，可 IDE 补全、可 `dataclasses.fields()` 反射；
2. **dict 读取兼容**：实现 `Mapping`，`block["k"]` / `.get(k, d)` / `k in block` / `dict(block)` /
   `for k, v in block.items()` 全部照旧可用。

`_present` 是这套设计的核心：记录「源数据里**真的写了**的键」。

- 属性访问永远返回字段值（缺键 = 该字段的声明缺省）；
- 映射访问只认 `_present`：`"preprocess" in block` 为 False、`block.get("preprocess")` 为 None。

这保证了从 dict 迁移到 dataclass 之后，**「YAML 里不写这个键」与「写了 null」的区别逐字不变**——
`preprocess` 三态（不写=只做 MAD / null=全关 / 字典=全量）、`filters` 三态
（缺键=默认池 / `[]`=无门槛 / null=无门槛）都依赖它。

`_extra` 保存源数据里存在、但类上未声明字段的键（只用于 `strategy.json` 这类历史产物：
校验只查必填键、允许额外键），`to_dict()` 会原样带回，避免「读一遍再写回去就丢字段」。

约定（子类必须遵守）：

- 只声明**只读**字段，不要在业务代码里修改（frozen 会拦住属性赋值）；
- 新增字段时同步 `config/grid_spec.py` 注册表（配置侧）或 `*_KEYS` 常量（交付侧），
  否则 `scripts/check_train_template.py` 会报红；
- 本模块是中立层工具：**不得** import 任何业务模块，也不得读盘。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, ClassVar


def as_list(value: Any) -> list:
    """`【可调参】` 字段的统一展开口：标量 → 单元素列表，列表/元组 → `list`。

    空列表 `[]` 当作「一个空值」返回 `[[]]`（与历史口径一致：`[]` 是显式写了一个值，
    与「没写这个键」不是同一件事）。
    """
    if isinstance(value, (list, tuple)):
        return list(value) if value else [value]
    return [value]


def to_plain(value: Any) -> Any:
    """递归转普通结构：`SpecBlock` → dict，`list`/`tuple` → list，其余原样返回。

    只用于「要交给 json / 日志 / 下游 dict API」的边界；内部读取一律走对象本身。
    """
    if isinstance(value, SpecBlock):
        return value.to_dict()
    if isinstance(value, (list, tuple)):
        return [to_plain(item_value) for item_value in value]
    if isinstance(value, Mapping):
        return {str(key_name): to_plain(item_value) for key_name, item_value in value.items()}
    return value


@dataclass(frozen=True)
class SpecBlock(Mapping[str, Any]):
    """只读配置块基类（子类 = `@dataclass(frozen=True)`，字段即具体属性）。"""

    #: 源数据里真实出现的**已声明字段名**（决定映射访问的可见键集合）
    _present: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)
    #: 源数据里出现、但类上未声明的键（历史产物兼容；`to_dict()` 原样带回）
    _extra: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    #: 字段名 → 值转换器（嵌套子块在这里声明；`None` 值原样透传的写法见各子类）
    _CONVERTERS: ClassVar[Mapping[str, Any]] = {}

    # ---- 反射工具 ----
    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        """本块声明的字段名（按声明顺序，排除 `_` 开头的内部字段）。"""
        return tuple(field_item.name for field_item in fields(cls) if not field_item.name.startswith("_"))

    @classmethod
    def required_fields(cls) -> tuple[str, ...]:
        """没有缺省值的字段（`strategy.json` 的必填块用）。"""
        return tuple(field_item.name for field_item in fields(cls)
                     if not field_item.name.startswith("_")
                     and field_item.default is MISSING and field_item.default_factory is MISSING)

    # ---- Mapping 协议（只认 _present / _extra，保留「缺键 vs null」）----
    def __getitem__(self, key: str) -> Any:
        if key in self._present:
            return getattr(self, key)
        if key in self._extra:
            return self._extra[key]
        raise KeyError(key)

    def __iter__(self) -> Any:
        names = self.field_names()
        return iter([n for n in names if n in self._present] + list(self._extra))

    def __len__(self) -> int:
        return sum(1 for _ in self)

    # ---- 落盘 / 传参边界 ----
    def to_dict(self) -> dict:
        """只输出「源数据里写了的键」+ `_extra`，递归转普通结构。

        **刻意不补缺省**：下游大量使用 `cfg.get("k", 消费方缺省)`，补缺省会让
        `get` 拿到 None 而不是消费方的缺省值，属于静默行为变化。
        """
        names = self.field_names()
        out = {n: to_plain(getattr(self, n)) for n in names if n in self._present}
        out.update({str(key_name): to_plain(item_value) for key_name, item_value in self._extra.items()})
        return out

    # ---- dict → 块（唯一的转换入口）----
    @classmethod
    def from_mapping(cls, raw: Any) -> "SpecBlock":
        """源 dict → 本块对象；未写的键不进 `_present`（属性取声明缺省）。

        嵌套子块由子类的 `_CONVERTERS` 声明；未知键进 `_extra`（不静默丢弃）。
        """
        if isinstance(raw, cls):
            return raw
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise SystemExit(
                f"[spec] {cls.__name__} 需要映射（dict），得到 {type(raw).__name__}：{raw!r}")
        names = set(cls.field_names())
        conv = cls._CONVERTERS
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for key, value in raw.items():
            key = str(key)
            if key not in names:
                extra[key] = value
                continue
            fn = conv.get(key)
            kwargs[key] = fn(value) if fn is not None else value
        present = frozenset(key_name for key_name in raw if str(key_name) in names)
        return cls(**kwargs, _present=present, _extra=extra)


def convert_nested(block_cls: Any) -> Any:
    """字段转换器：映射 → 子块对象；`None` / 非映射原样透传（如 `preprocess: null/false`）。"""
    def _convert(value: Any) -> Any:
        if isinstance(value, Mapping):
            return block_cls.from_mapping(value)
        return value
    return _convert


def convert_nested_list(block_cls: Any) -> Any:
    """字段转换器：映射列表 → 子块元组；`None` 原样透传（`filters: null`）。"""
    def _convert(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return tuple(block_cls.from_mapping(item_value) for item_value in value)
        return value
    return _convert


def convert_keyed(block_cls: Any, key_of: Any=str) -> Any:
    """字段转换器：`{档位: 映射}` → `{档位: 子块}`（如 `strategy_timings.items` 的逐档参数）。"""
    def _convert(value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        return {key_of(key_name): block_cls.from_mapping(item_value) for key_name, item_value in value.items()}
    return _convert


__all__ = ["SpecBlock", "as_list", "to_plain", "convert_nested", "convert_nested_list",
           "convert_keyed"]
