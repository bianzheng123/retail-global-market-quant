# -*- coding: utf-8 -*-
"""timings.s1_candidates.candidate_pool：**因子候选池展开**（对应选股 s1 的建池）。

`factors.candidates`（类型 × `factor_params` 网格） × `norm_window` → `FactorInstance` 列表。
未知键 / 未知因子 / 参数不匹配一律当场报错（与主链路同一个 `check_params`）；
重复实例静默去重，避免同一因子算两遍、权重被平摊。

## 两种写法（2026-11-05 起）

| 写法 | 例子 | 候选实例数 |
|---|---|---|
| **引用因子库**（推荐） | `candidates: [set:all]` / `[set:ohlcv]` | **等于因子数**（库里一个因子一组参数） |
| 内联（退路，仍支持参数数组） | `[{factor: vol, factor_params: {window: [10, 20]}}]` | 因子 × 参数取值 × 窗口 |

`set:<库名>` 的语义与选股侧 `strategy_equity_selection.para.preprocess.candidates: [set:<集合名>]` 完全同形
（token 规则真身 `timings.config.sets.is_set_token`，展开真身 `expand_token`）。
两种写法**可以混写**：`[set:ohlcv, {factor: nav_dd, factor_params: {window: 120}}]`
——库提供标准成员，内联补一个「库里没有的参数组合」。

引用库时若 `cfg` 没写 `norm_window`，取**被引用库声明的窗口**；引用多个库且窗口不一致
则报错（不猜）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple

from timings import factors as _factors
from timings.config import sets as _sets
from timings.config.params import cartesian

#: `factors` 块允许的键（预研配置里的因子池）
#: 2026-11-19：`norm_window` 从池里移除——分位窗口是**逐因子**口径，真身
#: `config/factor_library/<子类>.yaml::timing.preprocess.norm.window`，实验不得覆盖。
POOL_KEYS = ("candidates",)
#: 因子池里每个候选允许的键
CANDIDATE_KEYS = ("factor", "factor_params")
#: 兼容导出：报告/日志的缺省回显（真身仍是逐因子配置）
DEFAULT_NORM_WINDOW = 252


@dataclass(frozen=True)
class FactorInstance:
    """一个**候选因子实例** = 因子类型 + 参数 + 分位窗口（三者共同决定一条分位序列）。

    `predict_days` = 该因子的**预测期**（来自 `factors.FACTOR_REGISTRY[name].predict_days`，
    不写在 YAML 里：它是因子自身的信号频率属性，不是可调阈值）。筛选按它取未来收益。
    """

    factor: str
    params: Dict[str, object] = field(default_factory=dict, repr=False)
    norm_window: int = 252
    predict_days: int = 5

    @property
    def label(self) -> str:
        """`vol(window=20)@252`：进筛选表 / 权重表 / 变体名，必须能唯一辨认参数。

        拼法真身是 `timings.factors.factor_registry.instance_label`（与 `CompositeTiming` 的权重键共用）。
        """
        return _factors.instance_label(self.factor, self.params, self.norm_window)

    @property
    def key(self) -> Tuple:
        """缓存键（同因子同参数同窗口只算一次分位）。"""
        return (self.factor, tuple(sorted((str(key_name), str(param_value)) for key_name, param_value in self.params.items())),
                int(self.norm_window))


def _expand_set_tokens(raw_cands: Sequence, *, where: str) -> List:
    """把 `candidates` 里的 `set:<库名>` token 就地展开成成员字典。

    顺序保持不变（库成员插在 token 出现的位置），因此混写的顺序语义可预期。
    分位窗口不再是池级参数：每个实例按自己的因子口径取（`sets.norm_window_of`）。
    """
    out: List = []
    for i, item in enumerate(raw_cands):
        if isinstance(item, str) and _sets.is_set_token(item):
            out.extend(_sets.expand_token(item, where=f"{where}.candidates[{i}]"))
        else:
            out.append(item)
    return out


def expand_pool(cfg: Mapping, *, where: str = "factors",
                market: str = None) -> List[FactorInstance]:
    """因子池配置 → 候选实例列表（类型 × `factor_params` 数组 × `norm_window` 数组）。

    `market`（2026-11-05 新增，`cn` / `us` 或 None）：按
    `FACTOR_REGISTRY[name].markets` **过滤市场不匹配的因子**——这是「用标普500 训练」的前提：
    宏观 / 市场宽度 / 指数估值 / 拥挤度 / 期货基差 / 信用利差六类因子是 A 股专属
    （`markets=("cn",)`），在美股目标上算出来的只会是错的东西（它们读 A 股落盘数据），
    必须在**建池阶段**就剔除，而不是等到算因子时才发现。

    未知键 / 未知因子 / 参数不匹配一律当场报错（与主链路同一个 `check_params`）。
    重复实例（两条候选展开出同一个三元组）静默去重，避免同一因子被算两遍、权重被平摊。
    """
    cfg = dict(cfg or {})
    extra = [key_name for key_name in cfg if key_name not in POOL_KEYS]
    if extra:
        raise SystemExit(
            f"[timings] {where} 出现未知键 {extra}；只允许 {list(POOL_KEYS)}"
            "（`candidates` 是因子池，`norm_window` 是滚动分位窗口，写数组 = 网格）")
    raw_cands = cfg.get("candidates")
    if not isinstance(raw_cands, Sequence) or isinstance(raw_cands, (str, bytes)) or not raw_cands:
        raise SystemExit(
            f"[timings] {where}.candidates 必须是非空列表，例如 "
            "[set:all]（引用因子库）或 [{factor: vol, factor_params: {window: [10, 20]}}]（内联）")
    # `set:<库名>` token 先展开（必须早于下面的「每项必须是映射」校验）
    raw_cands = _expand_set_tokens(raw_cands, where=where)

    out: List[FactorInstance] = []
    seen = set()
    dropped: List[tuple] = []          # 市场不匹配被剔除的 (因子, 该因子可用市场)
    for i, item in enumerate(raw_cands):
        spot = f"{where}.candidates[{i}]"
        if not isinstance(item, Mapping):
            raise SystemExit(
                f"[timings] {spot} 必须是映射 {{factor, factor_params}}，"
                f"或形如 `set:<库名>` 的字符串 token（可用库 {list(_sets.set_names())}）")
        bad = [key_name for key_name in item if key_name not in CANDIDATE_KEYS]
        if bad:
            raise SystemExit(f"[timings] {spot} 出现未知键 {bad}；只允许 {list(CANDIDATE_KEYS)}"
                             "（权重由 composite 的 weight_scheme 决定，不在因子池里写）")
        fname = item.get("factor")
        if not fname:
            raise SystemExit(f"[timings] {spot}.factor 必填（可选 {list(_factors.FACTOR_NAMES)}）")
        spec = _factors.get_factor(fname)
        if market and str(market) not in spec.markets:
            dropped.append((spec.name, tuple(spec.markets)))
            continue
        for fparams in cartesian(dict(item.get("factor_params") or {})):
            checked = _factors.check_params(spec, fparams)
            # 分位窗口逐因子取（真身 config/factor_library/<子类>.yaml::timing.preprocess.norm.window）
            nw_i = int(_sets.norm_window_of(spec.name))
            inst = FactorInstance(spec.name, dict(checked), nw_i,
                                  predict_days=int(getattr(spec, "predict_days", 5)))
            if inst.key in seen:
                continue
            seen.add(inst.key)
            out.append(inst)
    if dropped and out:
        names = sorted({n for n, _ in dropped})
        print(f"[timings] ⚠️ {where}：剔除 {len(names)} 个与 market={market} 不匹配的因子 "
              f"{names}（它们只在 {sorted({market_name for _, ms in dropped for market_name in ms})} 可用），"
              f"实际候选 {len(out)} 个实例", flush=True)
    if not out:
        avail = [n for n, factor_spec in _factors.FACTOR_REGISTRY.items()
                 if not market or str(market) in factor_spec.markets]
        raise SystemExit(
            f"[timings] {where} 展开后没有任何候选因子实例"
            + (f"（market={market} 下可用因子 {avail}）" if market else "")
            + (f"；被剔除的市场不匹配因子 {sorted({n for n, _ in dropped})}" if dropped else ""))
    return out


__all__ = ["CANDIDATE_KEYS", "DEFAULT_NORM_WINDOW", "POOL_KEYS", "FactorInstance", "expand_pool"]
