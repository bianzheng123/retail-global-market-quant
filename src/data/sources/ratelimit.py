# -*- coding: utf-8 -*-
"""`data.sources.ratelimit`：源端调用的**滑动窗口限流器**（跨源共用）。

港美股三个源（富途 / 新浪 / 东财备源）都受「每分钟最多 N 次」约束，
限流口径必须只有一份，否则同一进程里两个源各算一套，实际请求量会翻倍。

## 边界

负责什么
    把「窗口内最多 N 次」的节流集中到一处，调用方每次请求前 `wait()`。

输入输出
    `RateLimiter(max_calls, window)`：`window` 秒内最多 `max_calls` 次；
    `wait()` 无返回，必要时阻塞到窗口释放。

明确不做什么
    不做重试（重试由各源按错误类型退避）、不做并发控制（进程内单实例即可）。
"""
from __future__ import annotations


class RateLimiter:
    """滑动窗口限流器。"""

    def __init__(self, max_calls: int, window: float) -> None:
        self.max_calls = max_calls
        self.window = window
        self._calls: list[float] = []

    def wait(self) -> None:
        """窗口满了就睡到有空位，然后记一次调用（唯一副作用是阻塞）。"""
        import time

        now = time.time()
        self._calls = [call_time for call_time in self._calls if now - call_time < self.window]
        if len(self._calls) >= self.max_calls:
            sleep_s = self.window - (now - self._calls[0]) + 0.5
            if sleep_s > 0:
                time.sleep(sleep_s)
            self._calls = []
        self._calls.append(time.time())


__all__ = ["RateLimiter"]
