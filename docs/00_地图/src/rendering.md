# 地图 · `src/rendering/`（渲染中立层） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/rendering/` 门面与 `html/`、`email/`。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`rendering/`（渲染中立层）

- **职责**：HTML 报告与邮件正文渲染；只吃调用方拍平的纯数据。
- **可以做什么**：import `common`；被报告 / 邮件调用方 import。
- **不许做什么**：import 任何业务包（含 `inference`）；发信；重算指标。
- **文件树**：
```
rendering/
├── rendering.py         # 渲染门面（纯数据 → HTML）
├── html/                # HTML 报告与图表      ↳ 1.1
└── email/               # 邮件正文              ↳ 1.2
```

### 1.1 `rendering/html/`

- **职责**：HTML 直出——CSS / 构件 / 表格 / 图表 / 页面装配。
- **可以做什么**：只吃纯数据；随包内嵌 `lightweight-charts`。
- **不许做什么**：读业务数据；写文件（落盘由调用方）。
- **文件树**：
```
html/
├── style.py             # 唯一 CSS + 语义色
├── fragments.py         # HTML 构件与转义
├── tables.py            # DataFrame → 表格
├── charts.py            # 声明式图表
├── assets.py            # 图表库内嵌资源
└── page.py              # Report 装配器
```

### 1.2 `rendering/email/`

- **职责**：邮件正文（纯文本 / HTML），不发信。
- **可以做什么**：只吃纯数据；场景渲染器各管一类邮件。
- **不许做什么**：SMTP 发信（在 `common/util/mail.py`）；读盘。
- **文件树**：
```
email/
├── text.py              # 纯文本构件
├── html.py              # HTML 邮件外壳
├── signal_daily.py      # 每日收盘信号
├── us_earnings_daily.py # 美股财报趋势
└── ic_alert.py          # 因子 IC 衰减告警
```
- **下级包**：无。
