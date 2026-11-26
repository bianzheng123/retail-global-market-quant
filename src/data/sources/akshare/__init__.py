# -*- coding: utf-8 -*-
"""akshare 数据源：预留扩展位，本次不装依赖、不写脚本。

⚠️ 2026-10-28 实测（决定不接 akshare 的原因）：
  - 东财行情域名 `push2his.eastmoney.com` / `1.push2his` / `82.push2his` / `push2delay`
    **全部 HTTP 000 连接失败**（`curl -4` 强制 IPv4 亦然；同域 `quote.eastmoney.com` 仍 200，
    属该批 IP 被限/路由异常）→ `akshare.stock_us_hist`（东财后端）跑不通。
  - `akshare.stock_us_daily`（新浪后端）官方文档明确：**无 start_date/end_date**、
    **不返回成交额**、`adjust` 底层数据多为前复权「实际效果受限」。
  - 结论：**美股日线直连新浪 HTTP**，见 `src/data/sources/sina/us_kline.py`（含成交额、全历史一次返回，
    且有独立测试与断点续传），本目录继续留空。

将来要接 akshare 的步骤（保持不变）：
  1. pyproject.toml 增加 akshare 依赖
  2. 新建 client.py（取数 + 限流重试）
  3. 在 `src/data/contract/format_adapter.py` 增加 `from_akshare_*()` 转换函数
  4. 实测单位口径（多数接口为股 / 元），补进 `docs/公共_术语与口径.md`「存储契约与单位口径」章的单位口径表
"""
