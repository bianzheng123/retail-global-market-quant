# -*- coding: utf-8 -*-
"""`data.sources.sec`：SEC EDGAR 公开数据（本包只服务美股基本面原始披露）。

为什么用 SEC（2026-11-12 实测结论）：免费「美股历史市值」序列没有可用源——Yahoo 403（本网络不通）、
FMP 该端点付费、stockanalysis 只给价格、tushare `us_daily` 有 `total_mv` 但本账号限流 1 次/小时。
SEC XBRL 给的是**原始股本披露 + 公告日**，是唯一免费、可审计、且天然可做 point-in-time 的来源。
"""
