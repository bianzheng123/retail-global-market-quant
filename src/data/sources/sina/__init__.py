# -*- coding: utf-8 -*-
"""新浪财经数据源：美股日线（不复权，全历史一次返回）。

为什么单独成目录：项目约定「采集代码按数据源分目录」（`src/data/<源>/`）。本目录是**直连新浪
HTTP 接口**，不依赖 akshare（akshare 的 `stock_us_daily` 后端也是新浪，但无时间范围参数、
不返回成交额、复权参数实际无效；而 `stock_us_hist` 后端东财 `push2his` 于 2026-10-28 实测
全部镜像 HTTP 000 不可达）。

接口：`US_MinKService.getDailyK?symbol=AAPL`
  返回 `[{d, o, h, l, c, v, a}]`：d 日期、o/h/l/c 美元、**v 股**、**a 美元**
  实测：AAPL 10,062 行（1984-09-07~2026-10-27）、BRK.B 带点代码可用、5 只连发 9.18s 无失败
  ⚠️ a 在部分标的/年份返回 "0"（源缺），adapter 归一为 None，禁止估算填充
  ⚠️ 该接口只有**不复权**（type/adjust/fq 参数均无效），复权因子走富途 get_rehab，hfq 本地算
"""
