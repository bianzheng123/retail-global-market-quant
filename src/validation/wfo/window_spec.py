# -*- coding: utf-8 -*-
"""validation.wfo.window_spec：**折窗口参数契约**（跨市场通用，不读 YAML、不读盘）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: validation/wfo/window_spec.py

## 两段折（2026-11-23 起的唯一范式）

每折只有两个几何段 + 一个角色：

  · `train_months`  —— **训练窗**月数（正整数）；
  · `eval_months`   —— **评估窗**月数（正整数）；
  · `eval_role`     —— 评估段的角色，必填、无缺省：
      - `valid`：训练期用，评估段**参与选参**（多因子 5 折即此角色）；
      - `test` ：终测用，评估段**只评估一次**（`test_model.py` 的 2 折滚动即此角色）；
  · `stride_months` —— **折月步长**（相邻两折折月相差几个月，缺省 12 = 每年同一月滚）。

折月 `m`（整数 `YYYYMM`）= **评估窗的最后一个月**（产物目录 `fold<YYYYMM>` 同此口径）。

**为什么删掉三段**：旧三段（train/valid/test）让「训练期必须自带测试段」，只能靠
`test_months: 0` 绕开，且 β 打分把训练/验证/测试耦合进一个选参公式。两段 + 角色把
「训练期看不到测试数据」变成**结构保证**：训练折的 role 恒为 `valid`，代码里没有任何路径
能拿到 `test` 段。

## 折数（只有一个步长可调）

折月**只由步长派生**：

    start_month, start_month + stride, start_month + 2*stride, …

  · `start_month` 由调用方从数据轴注入
    （`= 轴起点月 + train_months + eval_months - 1`，训练/评估窗不得越出轴）；
  · 末折判定：**评估窗起点不得晚于轴末月**（`fold_month ≤ 轴末月 + eval_months − 1`），
    因此末折的评估窗可能被数据末端裁短。
  · `stride_months: 12` = 每年同一月滚；`6` = 每半年一折；`24` = 隔年滚。

月份算术（`add_months` / `ym_span`）**只在 `validation.wfo.windows` 实现一次**，本模块只调用。
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping

#: 评估段角色：`valid`（训练期选参）/ `test`（终测只评估）。**必填、无缺省**。
EVAL_ROLES = ("valid", "test")


def _check_month(ym: Any, name: str) -> int:
    """`YYYYMM` 整数校验（1 月 ≤ 12；年份 4 位）。"""
    try:
        value = int(ym)
    except (TypeError, ValueError):
        raise SystemExit(f"[validation.wfo] {name} 必须是 YYYYMM 整数，得到 {ym!r}") from None
    if not (100001 <= value <= 999912) or not (1 <= value % 100 <= 12):
        raise SystemExit(f"[validation.wfo] {name}={value} 不是合法月份（应形如 202607）")
    return value


@dataclass(frozen=True)
class FoldSpec:
    """一次滚动验证的折几何（不可变；运行期只读）。

    train_months : 训练窗月数（正整数）
    eval_months  : 评估窗月数（正整数）
    eval_role    : 评估段角色，必填（`valid` / `test`），空串直接报错
    start_month  : 折月下界（= 数据轴起点月 + train + eval − 1，由调用方注入）
    end_month    : 数据轴末月（折月上界按「评估窗起点不晚于它」判定）
    stride_months: 折月步长（正整数；12 = 每年同一月滚）
    expanding    : `True` = 扩窗（训练窗起点钉在 `axis_start_month`、随折递增），
                   `train_months` 退化为**最小**训练月数；扩窗仍只用该折评估窗之前的数据
    axis_start_month: 扩窗锚点（= 数据轴起点月），只在 `expanding=True` 时使用
    """

    train_months: int = 36
    eval_months: int = 12
    eval_role: str = ""
    start_month: int = 201601
    end_month: int = 202612
    stride_months: int = 12
    expanding: bool = False
    axis_start_month: int = 0

    def __post_init__(self) -> None:
        role = str(self.eval_role or "").strip().lower()
        if role not in EVAL_ROLES:
            raise SystemExit(
                f"[validation.wfo] eval_role 必须是 {list(EVAL_ROLES)} 之一且**必填**，"
                f"得到 {self.eval_role!r}（训练期写 valid、终测写 test）")
        object.__setattr__(self, "eval_role", role)
        for name in ("train_months", "eval_months", "stride_months"):
            field_value = int(getattr(self, name))
            if field_value < 1:
                raise SystemExit(f"[validation.wfo] {name} 必须是正整数，得到 {field_value}")
            object.__setattr__(self, name, field_value)
        start = _check_month(self.start_month, "start_month")
        end = _check_month(self.end_month, "end_month")
        if end < start:
            raise SystemExit(f"[validation.wfo] end_month={end} 早于 start_month={start}")
        object.__setattr__(self, "start_month", start)
        object.__setattr__(self, "end_month", end)

    # ------------------------------------------------------------------ #
    @property
    def active_months(self) -> tuple:
        """运行期真正生效的 `(train_months, eval_months)`。"""
        return (int(self.train_months), int(self.eval_months))

    @property
    def last_fold_month(self) -> int:
        """末折月的上界：评估窗起点不得晚于轴末月。"""
        from validation.wfo.windows import add_months
        return add_months(int(self.end_month), int(self.eval_months) - 1)

    def resolve_months(self) -> List[int]:
        """折月清单（唯一派生规则）：`start_month + k * stride_months`，k 使折月 ≤ 末折上界。

        步长 < `eval_months` 时相邻折评估窗会**重叠**（`role=test` 的折外拼接由
        `validation.wfo.report.concat_oos` 先到先占去重），只告警；
        末折评估窗越过轴末月（被数据末端裁短）只告警。
        """
        from validation.wfo.windows import add_months, ym_index

        step = int(self.stride_months)
        limit = self.last_fold_month
        span = ym_index(limit) - ym_index(self.start_month)
        if span < 0:
            return []
        if step < int(self.eval_months):
            print(f"[validation.wfo] ⚠️ stride_months={step} < eval_months={self.eval_months}："
                  f"相邻折评估窗会重叠（role=test 的拼接按先到先占去重）", flush=True)
        months = [add_months(self.start_month, k * step)
                  for k in range(0, span // step + 1)]
        if months and months[-1] > int(self.end_month):
            print(f"[validation.wfo] ⚠️ 末折 {months[-1]} 的评估窗越过轴末月 {self.end_month}"
                  f"（按数据末端裁短）", flush=True)
        return months

    def replace(self, **kw: Any) -> "FoldSpec":
        """返回替换若干字段后的新契约（命令行临时覆盖用）。"""
        cur = {field_item.name: getattr(self, field_item.name) for field_item in fields(self)}
        cur.update(kw)
        return FoldSpec(**cur)

    def to_dict(self) -> Dict[str, Any]:
        return {"train_months": int(self.train_months),
                "eval_months": int(self.eval_months),
                "eval_role": self.eval_role,
                "start_month": int(self.start_month),
                "end_month": int(self.end_month),
                "stride_months": int(self.stride_months),
                "expanding": bool(self.expanding)}

    @classmethod
    def from_mapping(cls, spec_cfg: Mapping[str, Any]) -> "FoldSpec":
        """从 dict 构造（键名与 `validation.*` 一致；`eval_role` 必填）。

        折数只由 `stride_months` 决定；折的月份边界只能由调用方按数据轴注入
        `start_month` / `end_month`。未声明的键不参与构造（YAML 层由字段表拦未知键）。
        """
        count_value = dict(spec_cfg or {})
        return cls(train_months=int(count_value.pop("train_months", 36)),
                   eval_months=int(count_value.pop("eval_months", 12)),
                   eval_role=str(count_value.pop("eval_role", "")),
                   start_month=int(count_value.pop("start_month", 201601)),
                   end_month=int(count_value.pop("end_month", 202612)),
                   stride_months=int(count_value.pop("stride_months", 12)))


def fold_spec_of_axis(axis_start_month: int, axis_end_month: int, *,
                      train_months: int, eval_months: int, eval_role: str,
                      stride_months: int, expanding: bool = False) -> FoldSpec:
    """数据轴 + 折几何 → `FoldSpec`（**首个可跑折的唯一公式**）。

    首个可跑折月 = `轴起点月 + train_months + eval_months − 1`：
    这样该折的训练窗起点恰好等于轴起点（两段紧邻、互不越出数据轴）。

    调用方只负责给出「轴起点月 / 轴末月」，公式只在这里写一次——
    `DataSplitter.parse()`、多因子回测、指数择时、美股财报 WFO 与终测链路必须共用本函数。
    """
    from validation.wfo.windows import add_months

    first = add_months(int(axis_start_month), int(train_months) + int(eval_months) - 1)
    return FoldSpec(train_months=int(train_months),
                    eval_months=int(eval_months),
                    eval_role=str(eval_role),
                    start_month=first,
                    end_month=int(axis_end_month),
                    stride_months=int(stride_months),
                    expanding=bool(expanding),
                    axis_start_month=int(axis_start_month))


__all__ = ["EVAL_ROLES", "FoldSpec", "fold_spec_of_axis"]
