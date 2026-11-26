# -*- coding: utf-8 -*-
"""rendering：**渲染中立层**（原 `src/rendering/html/`，2026-11-11 按输出载体重分类）。

一句话：谁要出人读产物，就调本包；本包不认识任何业务包。

## 按输出载体分子包（**导入必须显式写到子包**）

```
rendering/
├── html/    HTML 报告 + 交互式图表（Report 装配器 / 片段构件 / 表格 / charts / CSS / 随包 JS）
└── email/   邮件正文（纯文本构件 TextMail / HTML 邮件构件 HtmlMail / 三个场景渲染器）
```

```python
from rendering.html import Report, charts, tables          # HTML 报告
from rendering.email import TextMail, HtmlMail              # 邮件正文构件
```

顶层**不再平铺导出**（`from rendering import Report` 属错误用法）：格式即目录，
调用方一眼就能看出自己在产 HTML 还是邮件。

## 边界（`scripts/smoke.py` 第 19 项机械校验）

* **不得 import** 任何业务包：`equity_selection.multifactor` / `equity_selection.earnings_event` / `timings` /
  `benchmark` / `inference` / `data` / `backtest` / `validation` / `common.factor_operator`；
* **只吃纯数据**（`str` / `list` / `dict` / `DataFrame`）。业务对象（`RunReport`、
  `StrategySignal`、实验 `spec` 片段）由调用方在**自己的包里**拍平成 payload 再传进来——
  这既避免了 `rendering ↔ inference` 循环 import，也让「取数字段」留在业务层、
  「怎么排版」留在渲染层；
* **不发信**：SMTP 发送仍在 `common.util.mail`（纯文本）与各调用方的发送函数里，
  本包只负责把「正文」拼出来；
* **没有 markdown 分支**：项目硬红线是「报告只产 HTML（2026-11-02 起不再生成 Markdown）」，
  因此不设 `rendering/markdown/`。真要恢复 Markdown 产出，先改红线与文档，再建目录。

## 与其它中立层的区别

`rendering` 只关心「怎么呈现」，不参与任何计算：绩效指标在 `backtest`/`validation`、
基准指数在 `benchmark`、因子算子在 `common.factor_operator`。删掉本包，任何回测与选股结果都不该变化。
"""
