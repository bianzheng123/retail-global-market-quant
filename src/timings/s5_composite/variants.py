# -*- coding: utf-8 -*-
"""timings.variants：**择时档位的展开与仓位序列生成**（中立层纯原语，两条策略线 + 择时研究共用）。

**库模块**（无可执行入口）：被 `equity_selection/multifactor/s6_backtest/`（回测网格）、
`equity_selection/multifactor/s6_backtest/`、`timings` import，不在文档锚点扫描范围内
（`scripts/smoke.py::SCAN_ROOTS` 不含 `src/timings/`）。

沿革：原在 `s6_backtest/run_backtest.py` → 2026-11-02 下沉 → 2026-11-04 上提到中立层并归入
`s5_composite/`。上提原因：这些原语只依赖 `timings` 自身（信号 → 仓位），与选股无关，
而择时研究与选股流程都要用，留在选股包里会让中立研究链路反向依赖选股包。
选股侧不再有 `variants.py` 薄壳，调用方直接 import 本模块。

对外名（供回测 / 研究侧共用）：
  `timing_params` / `cartesian` / `variant_label` / `signal_of_label` /
  `expand_timings` / `timing_position` / `clip_position` / `cap_label`。
"""
from __future__ import annotations

import hashlib
import itertools
from collections.abc import Mapping
from typing import Any, List

#: 网格展开的笛卡尔积（s1 因子池展开也用它；真身在配置侧 `config/params.py`）
from timings.config.params import cartesian

#: 档位允许的键：`bench`（2026-11-11）是该档的择时基准覆盖（缺省跟 `backtest.timing_bench`），
#: 交付物（predict.yaml）靠它记住「信号绑哪条指数」——推理侧没有 backtest 块可读。
_TIMING_KEYS = ("enabled", "signal", "params", "bench")

#: 不参与网格展开的 params 键：`buckets` 是一整份「有序分档规则」（逐元素展开会产出半套规则），
#: `factors` 是一整份「因子清单」（逐元素展开等于拆散一个合成信号），
#: `weights` 是运行期注入的学习结果（不是 YAML 字段，写了也没意义），
#: `levels` / `rule_learn` 是 `signal: levels` 的整块档位表 / 学习块（拆开就是半套规则）。
#: `screen` 是一整份「择时因子池 + 七步筛选」声明（2026-11-11），拆开就不是同一个池了。
#: `sigmoid` 是子块：它的 `k` / `center` **可以**写数组做网格，由 `expand_params` 单独展开。
NO_GRID_KEYS = ("buckets", "linear", "factors", "weights", "levels", "rule_learn", "screen",
                # 三段式择时（2026-11-17）：五个**参数字块**整块冻结，绝不逐键摊开成网格
                # （子块内是「窗口 + 阈值 + 开关」的组合语义，拆开单键会配出无意义的组合）
                "anchor", "bottom", "crisis", "top", "style_gate")


def _freeze(payload: Any) -> Any:
    """把 params（可能含嵌套 dict/list，如 `factor_params` / `buckets` / `factors`）转成可哈希键。

    仓位缓存 key 必须覆盖**全部影响结果的参数**：少覆盖一个（例如 `buckets` 的阈值、
    `factors` 里的某个因子权重）就会让不同方案共用同一条仓位序列，回测结果与配置对不上。
    """
    if isinstance(payload, dict):
        return tuple(sorted((str(param_name), _freeze(item_value)) for param_name, item_value in payload.items()))
    if isinstance(payload, (list, tuple)):
        return tuple(_freeze(item_value) for item_value in payload)
    return payload


def variant_label(signal: str, params: dict) -> str:
    """变体的可读 label：`factor:ma_dev` / `composite:max_icir-k8-3f`。

    名字进 `scan.csv` / `scan_grid.csv` 的 `timings` 列与报告，只写 `factor`
    会让「同一轮扫了哪几个因子」不可辨认；`composite` 还要带上**权重档**与 **sigmoid 斜率**
    （2026-11-04：同一轮并排比较 equal / fixed / max_icir × 不同 k，
    不带这两项就会出现多个同名方案，报告与表格对不上）。
    """
    params_dict = dict(params or {})
    signal_name = str(signal)
    if signal_name == "composite":
        ws = str(params_dict.get("weight_scheme") or "equal")
        base = f"composite:{ws}"
        sig = params_dict.get("sigmoid") or {}
        if isinstance(sig, dict) and sig.get("k") is not None:
            base += f"-k{float(sig['k']):g}"
        lin = params_dict.get("linear")
        if isinstance(lin, dict) and lin.get("cap_lo") is not None:
            base += f"-lin{float(lin['cap_lo']):g}"
        # 因子池档（2026-11-11）：材料写 `-screen`，否则「池筛出来的因子」与「手写清单」
        # 会在 `scan.csv` / `scan_grid.csv` 里撞成同一个 label。
        if params_dict.get("screen") is not None:
            base += "-screen"
        n = len(params_dict.get("factors") or [])
        return f"{base}-{n}f" if n else base
    if signal_name == "levels":
        # 档位方案的辨识信息 = 冻结/学习 + 档数 + 参数摘要（阈值不同也必须能区分）
        fixed = params_dict.get("levels")
        learn = params_dict.get("rule_learn") or {}
        positions = fixed if fixed else (learn.get("levels") if isinstance(learn, dict) else None)
        n = len(positions or [])
        kind = "fix" if fixed else "learn"
        return f"levels:{kind}{n}档-{_digest(params_dict)}" if n else f"levels:{kind}-{_digest(params_dict)}"
    if signal_name == "three_stage":
        # 三段式的辨识信息 = 趋势锚周期 + **开了哪几层** + 参数摘要
        # （层开关不同必须能区分：消融四臂在 scan / 报告里靠它对齐；
        #   0.85 与 0.90 这类阈值差异靠摘要区分，防撞名）
        anchor = params_dict.get("anchor") or {}
        ma_window = anchor.get("ma_window") if isinstance(anchor, dict) else None
        base = (f"three_stage:MA{_fmt_num(ma_window)}" if ma_window is not None
                else "three_stage")
        # 样式旋钮也进 label（2026-11-17）：同一轮并排比较 ±1.5% / ±2% / 三档时，
        # 不带这两个片段会撞成同名（摘要相同则 digest 也相同 → 报告表格对不上）。
        if isinstance(anchor, dict):
            band = anchor.get("hysteresis")
            mid_pos = anchor.get("mid_pos")
            try:
                if band is not None and float(band) > 0:
                    base += f"-h{float(band) * 100:g}"
            except (TypeError, ValueError):
                pass
            if mid_pos is not None:
                base += f"-m{_fmt_num(mid_pos)}"
        layers = [tag for tag, key in (("bot", "bottom"), ("cri", "crisis"), ("top", "top"))
                  if params_dict.get(key) is not None]
        tag = "-".join(layers) if layers else "anchor"
        return f"{base}-{tag}-{_digest(params_dict)}"
    if signal_name == "dual_ma":
        # 双均线的辨识信息 = 快/慢线周期（不同周期必须能区分：scan / 报告 / 逐折表都靠它）
        fast, slow = params_dict.get("fast"), params_dict.get("slow")
        if fast is None or slow is None:
            return f"dual_ma:{_digest(params_dict)}"
        base = f"dual_ma:{_fmt_num(fast)}-{_fmt_num(slow)}"
        ap, bp = params_dict.get("above_pos"), params_dict.get("below_pos")
        # 仓位不是「上线满仓 / 下线空仓」时补仓位信息，否则同周期不同仓位会撞名
        if ap is not None and bp is not None:
            try:
                if float(ap) != 1.0 or float(bp) != 0.0:
                    base += f"-a{_fmt_num(ap)}b{_fmt_num(bp)}"
            except (TypeError, ValueError):
                base += f"-{_digest(params_dict)}"
        return base
    return signal_name


def _fmt_num(value: Any) -> str:
    """数值 → label 片段（整数不带小数点，浮点最多 3 位）。"""
    try:
        float_value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{int(float_value)}" if float(float_value).is_integer() else f"{float_value:g}"


def _digest(params: dict) -> str:
    """参数摘要（6 位）：`levels` 的阈值/档位不同必须给出不同变体名。"""
    return hashlib.md5(repr(_freeze(params)).encode()).hexdigest()[:6]


def signal_of_label(label: str) -> str:
    """变体 label → 注册表信号名（`factor:ma_dev` → `factor`；`none` / 旧式名原样返回）。

    `timing_grid` 的键是 label（同一轮可扫多个因子），而 `build_signal` 的第一个参数是
    注册表名——两处命名空间不同，转换必须走这一处，否则 `build_signal("factor:ma_dev")`
    会报未知择时器。
    """
    signal_name = str(label)
    return signal_name.split(":", 1)[0] if ":" in signal_name else signal_name


#: 需要 ③④ 七步筛选（分位矩阵 + 训练窗筛选帧）的信号名——**唯一声明处**。
#: 只有 `composite` 需要：`levels` 的准入走事件统计（`rule_learn`）或直接按冻结档位求值，
#: `dual_ma` 直接在价格均线上给仓位；两者都不经过线性 IC / 单调 / 换手 / 共线门槛。
#: 加新信号时**先问一句**「它要不要 frame（训练窗七步筛选结果）」：
#: 要就登记在这里，不要就别加（加错了会用空矩阵跑筛选，或白烧几十分钟）。
SCREEN_SIGNALS = ("composite",)


def needs_factor_screen(variants: Any) -> bool:
    """这批（已展开的）档位里有没有需要跑 ③④ 七步筛选的方案。

    编排层两处（`timings/asset.py::run` 与 `s6_backtest/scan.py::run_folds`）共用本判定：
    以前各写一份 `signal != "levels"`，加 `dual_ma` 后就会被误判成「需要筛选」。
    """
    return any(str(item_value.get("signal")) in SCREEN_SIGNALS
               for item_value in (variants or []) if item_value.get("enabled"))


def timing_params(timing_cfg: dict) -> Any:
    """择时档位 -> (signal, params)；未知键直接报错（旧平铺写法已删除）。"""
    extra = [param_name for param_name in timing_cfg if param_name not in _TIMING_KEYS]
    if extra:
        raise SystemExit(
            f"[timings] strategy_timings.items 档位出现未知键 {extra}；只接受 {list(_TIMING_KEYS)}。\n"
            "  旧平铺写法（ma_fast / ma_slow / above_pos / below_pos）已删除，"
            "请写进 params：params: {factor: ma_dev, factor_params: {fast: 20, slow: 60}, …}")
    if not timing_cfg.get("enabled"):
        # 关闭档（不择时）不需要 signal：固定成 `none` 变体
        return "none", dict(timing_cfg.get("params", {}) or {})
    if not timing_cfg.get("signal"):
        raise SystemExit(
            "[timings] strategy_timings.items 档位缺 signal：只有 `signal: composite`（多因子合成）一种口径；\n"
            "  单因子请写 `signal: composite` + `factors: [{factor: <因子名>, factor_params: {...}, weight: 1.0}]`")
    signal = str(timing_cfg.get("signal"))
    params = dict(timing_cfg.get("params", {}) or {})
    return signal, params


#: 非价格数据源 -> (落盘路径常量名, 补数命令)。`TimingContext` 的缺省读盘口径必须与此一致
#: （见 `timings/s2_preprocess/timing_context.py` 构造函数里的 `_*_path` 缺省值）。
_STORE_SOURCES = {
    "crowding": ("CROWDING_DAILY", "python scripts/fetch.py breadth-daily"),
    "breadth": ("BREADTH_DAILY", "python scripts/fetch.py breadth-daily"),
    "futures": ("BASIS_DAILY", "python scripts/fetch.py futures"),
    "holding": ("HOLDING_DAILY", "python scripts/fetch.py futures"),
    "credit": ("CREDIT_SPREAD", "python scripts/fetch.py credit"),
}

#: 数据完整性守卫阈值：某数据源在择时区间内的**有效交易日占比**低于它即报错。
#: 这是「契约守卫」（防静默落 `default_pos` 把择时实验做成基线），不是策略参数，故留代码。
#: 取 0.50 而非更高：宏观/信用类数据源早年本来就有缺口，但过半缺失只可能是「没补数」。
MIN_DATA_COVERAGE = 0.50

#: 文件 -> 交易日集合（同一份文件在 16 档 × 8 折里只读一次）
_FILE_DAYS_CACHE: dict = {}


def _file_days(path: str) -> set:
    """读过某落盘宽表的 `trade_date` 列并缓存（只读一列，4815 行量级）。"""
    if path in _FILE_DAYS_CACHE:
        return _FILE_DAYS_CACHE[path]
    import os

    import pandas as pd

    days = set()
    if os.path.exists(path):
        try:
            index_frame = pd.read_parquet(path, columns=["trade_date"])
            days = {str(day_text)[:8] for day_text in index_frame["trade_date"].tolist()}
        except Exception:                                   # 表结构异常 = 视为不可用
            days = set()
    _FILE_DAYS_CACHE[path] = days
    return days


def _factor_names_of_params(params: dict) -> list:
    """该择时档位实际用到的**因子名**（覆盖三种写法）。

    · `params.factors[i].factor`   —— composite 多因子（手写清单 / 冻结结果）
    · `params.factor`              —— 历史单因子平铺
    · `params.rule_learn.candidates[i].factor` —— levels 学习形态

    `params.screen`（择时因子池）不在这里解析：池层面必然混着「本对象算不出来」的因子，
    守卫要等 `freeze_composite` 剔除后按冻结出的 `factors` 校验（见 `timing_position`）。
    """
    names = []
    for it in params.get("factors") or []:
        if isinstance(it, dict) and it.get("factor"):
            names.append(str(it["factor"]))
    if params.get("factor"):
        names.append(str(params["factor"]))
    for it in (params.get("rule_learn") or {}).get("candidates") or []:
        if isinstance(it, dict) and it.get("factor"):
            names.append(str(it["factor"]))
    return names


def _needs_of_params(params: dict) -> set:
    """该择时档位实际用到的数据依赖（只解析 YAML 里写出的因子名）。

    未登记的因子名**不在这里报错**——求值阶段会自己抛「未知因子」，守卫只负责数据面。
    """
    from timings import FACTOR_REGISTRY

    needs = set()
    for n in _factor_names_of_params(params or {}):
        spec = FACTOR_REGISTRY.get(n)
        if spec is not None:
            needs |= set(spec.needs)
    return needs


def guard_data_needs(params: dict, bench_frames: Any, bench: str,
                     where: str = "params.factors") -> None:
    """开跑前校验**非价格数据源**存在且覆盖择时区间，缺失即 `SystemExit`。

    为什么必须有这道守卫：`TimingContext` 对缺失数据源是「惰性读盘 + 查不到返回 None」，
    因子于是返回全 NaN，`CompositeTiming` 把全 NaN 一律当「无信号」→ 落 `default_pos`
    （= 满仓）。后果是**择时实验静默退化成基线**，而报告上看起来只是「该信号无效」。
    历史教训：宽度数据一度只覆盖 2025 年之后，2010~2024 的宽度择时档全部等于满仓。

    判据：数据源在 `bench_frames.index`（本档择时区间）内的有效交易日占比
    `< MIN_DATA_COVERAGE` 即失败，并给出补数命令。

    `where`（2026-11-11）：报错文案里指回 YAML 的位置（因子池档要指 `params.screen.candidates`）。
    """
    needs = _needs_of_params(params or {})
    if not needs:
        return
    from data.store import paths as _dc

    # 自建指数（smallFreeCapLiq / smallcap / *_etf）没有 index_dailybasic → 估值类因子必然全 NaN
    if "valuation" in needs and not _has_valuation(bench):
        raise SystemExit(
            f"[timings] 择时基准 {bench!r} 没有估值数据（index_dailybasic），"
            f"但档位里有估值类因子 {_factors_with_need(params, 'valuation')}。\n"
            f"  修复：从 {where} 里去掉估值类因子，或把 backtest.timing_bench 换成官方宽基")

    raw_index = getattr(bench_frames, "index", None)
    days = [] if raw_index is None else [str(day_text) for day_text in raw_index]
    if not days:
        return
    problems = []
    for need, (attr, cmd) in _STORE_SOURCES.items():
        if need not in needs:
            continue
        path = getattr(_dc, attr, "")
        have = _file_days(path)
        if not have:
            problems.append(f"{need}: 数据文件缺失或不可读 → {path}\n"
                            f"    补数：{cmd}")
            continue
        hit = len(have & set(days))
        ratio = hit / max(1, len(days))
        if ratio < MIN_DATA_COVERAGE:
            problems.append(
                f"{need}: 择时区间 {days[0]}~{days[-1]} 内只有 {hit}/{len(days)} 天有数据"
                f"（覆盖率 {ratio:.1%} < {MIN_DATA_COVERAGE:.0%}）→ {path}\n"
                f"    补数：{cmd}\n"
                "    不补的话该因子会全 NaN、仓位静默落 default_pos（等于没择时）")
    if problems:
        raise SystemExit(
            "[timings] 择时数据源不可用，已阻止开跑（避免把「没数据」误读成「信号无效」）：\n  - "
            + "\n  - ".join(problems))


def _factors_with_need(params: dict, need: str) -> list:
    """筛出声明了某个 need 的因子名（只服务报错文案）。"""
    from timings import FACTOR_REGISTRY

    out = []
    for n in _factor_names_of_params(params or {}):
        spec = FACTOR_REGISTRY.get(n)
        if spec is not None and need in spec.needs and n not in out:
            out.append(n)
    return out


def _has_valuation(bench: str) -> bool:
    """择时基准是否有估值数据（= `TimingContext` 实际会去读的那个文件存不存在）。

    判据与 `timings/s2_preprocess/timing_context.py` 的 `valuation = load_valuation(valuation_path(bench_key))`
    完全同源：只有官方宽基有 `index_dailybasic`，自建指数（smallFreeCapLiq / smallcap / *_etf）没有。
    判不了（导入失败等）时返回 True —— 守卫只拦「确定没数据」的情况，不制造误伤。
    """
    import os

    try:
        from timings.s2_preprocess.timing_context import valuation_path
        return os.path.exists(valuation_path(str(bench)))
    except Exception:
        return True


def timing_position(timing_cfg: dict, trade_days: Any, bench_frames: Any, bench_nav: Any, cache: dict,
                    bench: str = "hs300", learn_span: Any=None, matrix_cache: dict = None,
                    screen_out: dict = None) -> Any:
    """择时档位 -> `{date: position}`；同一 (bench, signal, 全量参数, 学习窗) 只算一次。

    `bench_frames` 是基准量价宽表（`DataFrame`，含 close/high/low/vol/amount；自建指数
    只有 close，见 `index/core.py::frames`），由调用方装配——因子需要哪些列由
    `timings.factors` 自己声明，这里不做列裁剪（宽表一次读盘，裁剪反而要复制）。

    `learn_span`（2026-11-07 新增）= 该折**训练窗** `(YYYYMMDD, YYYYMMDD)`，服务两种
    「训练窗内学」的形态：

    * `signal: levels` + `params.rule_learn` —— 学布尔规则；
    * `signal: composite` + `params.screen` —— **择时因子池 + 七步筛选（2026-11-11）**：
      本函数把入选因子冻结成 `params.factors`（等权）再走既有求值，测试窗只评估。

    老路径（`composite` + 手写 `factors` / 冻结 `levels`）不传该参数，行为逐位不变。

    `screen_out`（可选，就地写入）：因子池档的筛选明细（`frame` / `factors` / `empty` …）。
    `matrix_cache`（可选）：进程级分位矩阵缓存 `{bench: {实例 key: 分位序列}}`，
    回测与推理各有一份仓位缓存，靠它避免把 46 个因子算两遍。
    """
    if not timing_cfg.get("enabled"):
        return None
    signal, params = timing_params(timing_cfg)
    # 数据面守卫（2026-11-07）：非价格数据源缺失 / 覆盖不足时直接失败，
    # 不然后面的全 NaN 会静默落 default_pos，把择时实验做成基线。
    # ⚠️ 因子池档（`params.screen`）**不在这里守卫**：候选池里必然有「本对象算不出来」的因子
    # （如 smallFreeCapLiq 只有 close → 估值类 / 依赖 high-low 的），要等 `freeze_composite` 按数据可得性
    # 剔除后再校验幸存者；在池层面校验会误伤（实测：smallFreeCapLiq + set:all 直接报「没有估值数据」）。
    if params.get("screen") is None:
        guard_data_needs(params, bench_frames, bench)
    # 缓存键必须带学习窗：不带的话不同折的同参数档会共用同一条仓位序列（静默前视）。
    # `_freeze(params)` 已递归覆盖 `rule_learn` / `screen` 的嵌套 dict，这里只需补窗口。
    key = (str(bench), signal, _freeze(params), tuple(learn_span or ()))
    meta_key = (key, "__screen__")
    if key in cache:
        if screen_out is not None and meta_key in cache:
            screen_out.clear()
            screen_out.update(cache[meta_key])
        return cache[key]
    if signal == "composite" and params.get("screen") is not None:
        from timings.s5_composite.pool_screen import freeze_composite
        info: dict = {}
        frozen, _frame = freeze_composite(params, trade_days, bench_frames, bench_nav, bench,
                                         learn_span, matrix_cache=matrix_cache,
                                         screen_out=info)
        cache[meta_key] = dict(info)
        if screen_out is not None:
            screen_out.clear()
            screen_out.update(info)
        if frozen is None:
            # 训练窗无因子过门槛：该档**不生效（满仓）**，不静默换档、不放宽门槛
            cache[key] = None
            return None
        params = frozen
    elif signal == "levels" and params.get("rule_learn"):
        params, _ = _freeze_learned_levels(params, trade_days, bench_frames, bench_nav,
                                          bench, learn_span)
    from timings import TimingContext, build_signal
    ctx = TimingContext(trade_days, bench_frames=bench_frames, nav=bench_nav, bench_key=bench)
    sig = build_signal(signal, params)
    pos = sig.position_series(ctx)
    cache[key] = pos
    desc = getattr(sig, "describe", None)
    print(f"[timings] 择时：{desc() if callable(desc) else signal}（基准 {bench}）", flush=True)
    return pos


def _freeze_learned_levels(params: dict, trade_days: Any, bench_frames: Any, bench_nav: Any, bench: str,
                           learn_span: Any) -> Any:
    """**学习形态 → 冻结档位**（交付链路「逐折学」的唯一入口，2026-11-07）。

    为什么在交付链路里现学、而不是让 `LevelsTiming` 自己学：`LevelsTiming` 只认冻结档位
    （`levels`），学习必须发生在**训练窗**内且需要 `fwd`（未来收益）——那属于编排层的信息，
    信号类内部不许碰未来数据（与 `CompositeTiming` 的硬契约同一条）。

    流程（全部在训练窗内）：

        params.rule_learn.candidates → expand_pool（时序因子实例）
          → score_matrix（折内全轴分位矩阵，一次算完）
          → forward_return(rebalance_days)              # 标签口径 = 执行周期
          → rule_learn.learn_levels(仅训练窗的行)        # 准入门槛来自 config/timings/gates.yaml
          → levels.to_params() → params.levels（冻结）   # 之后走既有求值/收尾，零改动

    没有 `learn_span` 就报错，**绝不**退回「用全区间学」——那是前视。
    """
    import pandas as pd

    from timings.config import params as _gate_params
    from timings.s1_candidates.candidate_pool import expand_pool
    from timings.s2_preprocess.timing_context import TimingContext
    from timings.s2_preprocess.matrix import score_matrix
    from timings.s3_single_filter import evaluate as _ev
    from timings.s5_composite import rule_learn as _rl
    from timings.s5_composite import levels as _lv

    rule = dict(params.get("rule_learn") or {})
    if learn_span is None:
        raise SystemExit(
            "[timings] `signal: levels` 的学习形态（`params.rule_learn`）必须绑定**训练窗**：\n"
            "  当前调用没给 learn_span（一次性切分 / 无 fold）。\n"
            "  修法：把 `validation.split.mode` 改成 `wfo`（逐折训练窗学规则、测试窗只评估）；\n"
            "  或者把规则学出来后写成冻结形态 `params.levels`（`learned_levels.json` 可直接粘）。\n"
            "  ⚠️ 不允许用全区间学 = 前视，这条没有兜底开关。")
    cands = rule.get("candidates")
    if not cands:
        raise SystemExit(
            "[timings] `params.rule_learn` 缺 `candidates`（学习用的时序因子池）：\n"
            "  交付链路没有「时序因子池」这个概念（选股因子池 ≠ 择时因子池），必须内联写。\n"
            "  写法：rule_learn: {levels: [0.0, 0.5, 1.0], literal_grid: {cmp: [lt], "
            "thresholds: [0.05, 0.10]}, candidates: [{factor: boll_pos, "
            "factor_params: {window: 20, k: 2.0}}, …]}\n"
            "  （预研链路 `timings.yaml` 可省略，那时用 `factors.candidates`）")
    missing = [param_name for param_name in ("norm_window", "default_pos") if params.get(param_name) is None]
    if missing:
        raise SystemExit(f"[timings] 学习形态缺 {missing}（levels 档位的公共参数，必须写全）")

    # 分位窗口已下沉到因子声明（`timing.preprocess.norm`），候选池字典只收 `candidates`
    nw = int(params["norm_window"])
    instances = expand_pool({"candidates": list(cands)},
                            where="params.rule_learn.candidates")
    tds = [str(day_text) for day_text in trade_days]
    ctx = TimingContext(tds, bench_frames=bench_frames, nav=bench_nav, bench_key=bench)
    matrix = score_matrix(instances, ctx)

    gates_all = _gate_params.load_gates()
    h = int(gates_all["common"]["rebalance_days"])       # 标签口径 = 执行周期（同一处真身）
    close = pd.Series(bench_frames["close"], dtype="float64").reindex(pd.Index(tds))
    fwd = _ev.forward_return(close, h)

    lo, hi = str(learn_span[0]), str(learn_span[1])
    days = [day_text for day_text in tds if lo <= day_text <= hi]
    if not days:
        raise SystemExit(f"[timings] 学习窗 {lo}~{hi} 与折内交易日无交集（trade_days "
                         f"{tds[0]}~{tds[-1]}）；检查 validation.split 的折几何")

    levels, stats = _rl.learn_levels(
        matrix, fwd, days,
        level_positions=list(rule["levels"]),
        grid=rule.get("literal_grid"),
        gates=gates_all["s5_rule_learn"],
        forward_days=h,
        instances={i.label: i for i in instances})
    n_sel = int((stats["status"] == "入选").sum()) if "status" in stats else 0
    print(f"[timings] 逐折学习（{bench}）：训练窗 {lo}~{hi}（{len(days)} 日，"
          f"{len(instances)} 个候选因子）→ {n_sel} 档入选 / 共 {len(levels)} 档（含兜底）",
          flush=True)
    frozen = {"norm_window": nw, "default_pos": params["default_pos"],
              "levels": _rl.to_params(levels)}
    # 规则原文进日志：出问题时不用回头翻产物就知道「这一折学的是什么」
    print(f"[timings] 逐折学习结果：{_lv.describe_levels(levels)}", flush=True)
    return frozen, stats


def clip_position(series: Any, cap: Any, trade_days: Any) -> Any:
    """把择时仓位序列裁到 `cap` 以内 —— **仓位上限的唯一裁剪点**（引擎内不再裁）。

    `cap=None` 原样返回；`series=None`（不择时）时生成常数仓位 `{day: cap}`，
    否则「不择时 + 有上限」会静默失效（引擎把 None 当满仓）。
    """
    if cap is None:
        return series
    cap_value = float(cap)
    if not (0.0 < cap_value <= 1.0):
        raise SystemExit(f"[timings] strategy.position_cap={cap!r} 越界：应为 (0, 1] 或 null")
    if series is None:
        return {str(day_text): cap_value for day_text in trade_days}
    return {str(param_name): min(float(item_value), cap_value) for param_name, item_value in series.items()}


def cap_label(label: str, cap: Any) -> str:
    """仓位上限并进变体 label（否则同择时不同 cap 会生成相同 key 互相覆盖）。"""
    return label if cap is None else f"{label}cap{float(cap):g}"


def expand_timings(timings: Any) -> List[dict]:
    """择时档位 -> 变体列表（`params` 里的**标量列表**展开成网格）。

    四条硬规则：

    * `buckets` **不参与网格展开**——它是一整份「有序分档规则」，逐元素展开会产出
      「只有一档」的半套规则（语义不完整、结果不可比）。想扫阈值就写多个 `timings` 档。
    * `factors` **不参与网格展开**——它是一整份「多因子合成清单」，拆开就不是同一个信号了。
    * `screen`（择时因子池 + 七步筛选）**不参与网格展开**——池是整份声明，拆开就不是同一个池。
    * `sigmoid` 是**子块**：它的 `k` / `center` 可以写数组，本函数按子键做笛卡尔展开
      （`{k: [4, 8], center: 0.5}` → 两档）。
    * `factor_params` 是嵌套映射，**整个当作一个参数值**（内部写列表不会展开；
      要扫因子自身的窗口，同样写多个 `timings` 档）。
    * 变体 label 用 `factor:因子名` / `composite:<权重档>-k<k>-<n>f`（见 `variant_label`），
      重名再缀 `#n`。

    未启用（enabled: false）的档位固定为一个 `none` 变体，不展开参数。
    """
    variants, seen = [], {}
    for tcfg in (timings or []):
        if not tcfg.get("enabled"):
            variants.append({"label": "none", "enabled": False, "signal": "none", "params": {},
                             "bench": str(tcfg.get("bench") or "")})
            continue
        signal, base_params = timing_params(tcfg)
        bench = str(tcfg.get("bench") or "")
        for params in expand_params(base_params):
            base = variant_label(signal, params)
            n = seen.get(base, 0)
            seen[base] = n + 1
            variants.append({"label": base if n == 0 else f"{base}#{n}",
                             "enabled": True, "signal": signal, "params": params,
                             "bench": bench})
    if not variants:
        variants.append({"label": "none", "enabled": False, "signal": "none", "params": {}})
    return variants


def expand_params(base_params: dict) -> List[dict]:
    """`params` → 多份 params：顶层标量列表展开 + `sigmoid` 子块的 `k/center` 展开。"""
    params = dict(base_params or {})
    fixed = {param_name: item_value for param_name, item_value in params.items() if param_name in NO_GRID_KEYS}
    grid = {param_name: item_value for param_name, item_value in params.items() if param_name not in NO_GRID_KEYS}
    sig = grid.pop("sigmoid", None)
    if isinstance(sig, Mapping):
        sig_keys = list(sig)
        sig_vals = [item_value if isinstance(item_value, (list, tuple)) else [item_value] for item_value in sig.values()]
        sig_choices = [dict(zip(sig_keys, combo)) for combo in itertools.product(*sig_vals)]
    elif sig is None:
        sig_choices = [None]
    else:
        sig_choices = [sig]
    out = []
    for expanded in cartesian(grid):
        for sg in sig_choices:
            one = {**expanded, **fixed}
            if sg is not None:
                one["sigmoid"] = sg
            out.append(one)
    return out or [dict(fixed)]


__all__ = [
    "NO_GRID_KEYS", "SCREEN_SIGNALS", "cap_label", "clip_position", "expand_params",
    "expand_timings", "guard_data_needs", "needs_factor_screen",
    "signal_of_label", "timing_params", "timing_position", "variant_label",
]
