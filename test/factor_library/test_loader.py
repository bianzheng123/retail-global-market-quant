# -*- coding: utf-8 -*-
"""`common.util.params.load_py` / `py_facts` 的装载自检（直跑脚本，不进 pytest）。

跑法：`python test/factor_library/test_loader.py`

断言：
  1. 按路径装载能拿到模块级 `FACTS`，模块带 `__file__`；
  2. `inspect.getsource` 可用（能力扫描与预热推导依赖它）；
  3. 装载不在 `config/` 下产生 `__pycache__`；
  4. mtime 变化后重新装载（拿到新内容，不是旧缓存）；
  5. 缺文件 / 缺 `FACTS` / `FACTS` 为空 → `ConfigError`；
  6. 模块里构造的 `FactorDecl` 能通过字段校验，`to_table()` 结构正确。
"""
from __future__ import annotations

import inspect
import os
import shutil
import sys
import tempfile
import textwrap

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.error.errors import ConfigError  # noqa: E402
from common.factor_operator.dual_form import catalog  # noqa: E402
from common.factor_operator.dual_form.decl import EquitySpec, FactorDecl  # noqa: E402
from common.util import params  # noqa: E402

_SOURCE = '''
from common.factor_operator.dual_form.decl import EquitySpec, FactorDecl

FACTS = {
    "probe_size": FactorDecl(
        id="probe_size", category="size", name="探针规模",
        lookback_days=5, inputs=("kline",), fn=lambda ctx: ctx["close"] * __MULT__,
        equity=EquitySpec(winsorize_k=2.5)),
}
'''


def _write(root: str, mult: float) -> str:
    os.makedirs(os.path.join(root, "factor_library"), exist_ok=True)
    path = os.path.join(root, "factor_library", "size.py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(textwrap.dedent(_SOURCE).replace("__MULT__", str(mult)))
    return path


def main() -> int:
    problems: list[str] = []
    root = tempfile.mkdtemp(prefix="quant_cfg_")
    previous = os.environ.get(params.CONFIG_DIR_ENV)
    os.environ[params.CONFIG_DIR_ENV] = root
    try:
        path = _write(root, -1.0)
        facts = params.py_facts("factor_library/size.py")
        decl = facts["probe_size"]
        if not isinstance(decl, FactorDecl):
            problems.append(f"FACTS 值不是 FactorDecl：{type(decl).__name__}")
        decl.validate(stem="size", in_timing_dir=False)

        module = params.load_py("factor_library/size.py")
        if not getattr(module, "__file__", ""):
            problems.append("模块缺 __file__（getsource 会失效）")
        source = inspect.getsource(decl.fn)
        if "ctx[" not in source:
            problems.append(f"inspect.getsource 不可用或内容异常：{source!r}")

        if os.path.isdir(os.path.join(root, "factor_library", "__pycache__")):
            problems.append("装载产生了 __pycache__（应当禁止写字节码）")

        table = decl.equity.to_table()
        if table["winsorize"] != {"enabled": True, "k": 2.5}:
            problems.append(f"EquitySpec.to_table 结构不对：{table}")

        # mtime 变化 → 重新装载（缓存按 mtime/size 失效）
        _write(root, -2.0)
        os.utime(path, (os.stat(path).st_atime, os.stat(path).st_mtime + 5))
        reloaded = params.py_facts("factor_library/size.py")["probe_size"]
        value = reloaded.fn({"close": 1.0})
        if float(value) != -2.0:
            problems.append(f"mtime 变化后未重新装载（期望 -2.0，得到 {value!r}）")

        try:
            params.load_py("factor_library/missing.py")
            problems.append("缺文件没有报错")
        except ConfigError:
            pass

        broken = os.path.join(root, "factor_library", "empty.py")
        with open(broken, "w", encoding="utf-8") as handle:
            handle.write("FACTS = {}\n")
        try:
            params.py_facts("factor_library/empty.py")
            problems.append("空 FACTS 没有报错")
        except ConfigError:
            pass
        os.remove(broken)   # 负例文件不能留在因子库里，否则 catalog 会把它当条目源

        # 装载层与面板计划：一条声明即可出计划
        catalog.reset_cache()
        entry = catalog.load(force=True)["probe_size"]
        plan = catalog.panel_plan(["probe_size"])
        if plan.warm_days != 5 or plan.needs != frozenset({"kline"}):
            problems.append(f"panel_plan 结果不对：{plan}")
        if entry.decl is None:
            problems.append("Entry 未持有 decl")
        print("[loader] 装载 / 重载 / getsource / 无 pycache / panel_plan 通过")
    finally:
        if previous is None:
            os.environ.pop(params.CONFIG_DIR_ENV, None)
        else:
            os.environ[params.CONFIG_DIR_ENV] = previous
        catalog.reset_cache()
        shutil.rmtree(root, ignore_errors=True)

    if problems:
        print("[loader] ✗ 问题：", file=sys.stderr)
        for message in problems:
            print(f"  · {message}", file=sys.stderr)
        return 1
    print("[loader] 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
