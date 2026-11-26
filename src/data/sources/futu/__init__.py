# -*- coding: utf-8 -*-
"""富途 OpenAPI 数据源：1min K线（需本机运行 FutuOpenD）。

⚠️ 非契约基准源，落盘前必须经 `src/data/contract/format_adapter.py` 归一（vol 股->手、amount 元->千元）。
"""
import os as _os

__all__ = []


def _prepare_futu_log_dir() -> None:
    """让 `import futu` 不会因 `$HOME` 不可写而失败。

    第三方库 `futu` 在**导入期**就会构造日志器：`FTLog.__init__` 把日志目录硬编码成
    `os.path.join(os.environ['HOME'], '.com.futunn.FutuOpenD')`，随后立刻
    `TimedRotatingFileHandler(...)` 打开 `py_<日期>.log`。目录不存在它会 `makedirs`，
    但**不检查也不处理不可写**——因此只要 `$HOME` 落在只读挂载上（容器只读根、
    `errors=remount-ro` 降级后的分区、磁盘满），`import futu` 就直接抛
    `OSError: [Errno 30] Read-only file system`，表现为 `data.sources.dataset_registry`
    里 4 个 futu 数据集「模块无法 import」，而真正的故障点在宿主机的 HOME 可写性，
    与取数代码毫无关系（2026-11-21 实测踩到）。

    修法选在包 `__init__`：Python 保证父包 `__init__` 先于任何子模块执行，
    而 `dataset_registry` 用 `importlib.import_module` 逐个导入子模块，
    所以这里是能赶在 `import futu` 之前动手的唯一位置。检测到 HOME 不可写时，
    临时把 `HOME` 指向可写备用目录——`futu` 只在导入期读一次该变量。

    检测用真实写入探针而非 `os.access`：后者在本机的只读挂载上恰好能返回 False，
    但它的语义依赖 uid/模式位，对「挂载点只读」并不总是可靠；写一个文件才是事实。
    """
    home = _os.environ.get("HOME")
    if not home:
        return
    log_dir = _os.path.join(home, ".com.futunn.FutuOpenD")
    try:
        _os.makedirs(log_dir, exist_ok=True)
        probe = _os.path.join(log_dir, ".write_probe")
        with open(probe, "a"):
            pass
        _os.unlink(probe)
        return  # HOME 可写，维持原样（日志仍落在用户真实目录）
    except OSError:
        pass
    # HOME 不可写：把整个 futu 日志家目录挪到可写位置。
    # 优先级：环境变量显式指定 > 系统临时目录。临时目录里按 uid 分目录，
    # 避免多用户/多进程互相覆盖日志。
    fallback = _os.environ.get("FUTU_LOG_HOME") or _os.path.join(
        _os.environ.get("TMPDIR") or "/tmp", "futu-home-%d" % _os.getuid()
    )
    try:
        _os.makedirs(fallback, exist_ok=True)
        _os.environ["HOME"] = fallback
    except OSError:
        # 连备用目录都建不出来就放弃——让 `import futu` 抛它自己的原始错误，
        # 错误信息比在这里吞掉更可诊断。
        pass


_prepare_futu_log_dir()
