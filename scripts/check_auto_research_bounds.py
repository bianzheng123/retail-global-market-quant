# -*- coding: utf-8 -*-
"""自动研究边界的机械守卫（长期运维脚本；`scripts/smoke.py` 第 29 项调用它）。

📌 文档同步点: docs/03_策略研究/自动研究要求.md（§1.3 回测框架禁改 + §1.9 改动落点 / §1.8 落地检查）

## 为什么需要它

`docs/03_策略研究/自动研究要求.md` 定了两条机械可判的铁律：

1. **回测框架禁改**（尺子不能自己改）：`src/validation/**`、`s6_backtest/**`、`test/golden/**`、
   成本/引擎/阈值真身、数据契约、池与基准口径 —— **代码 / 配置语义 diff 非空**即违规
   （判据不是字节 diff：`.py` 剥掉全部 docstring 后比 AST、`.yaml` 比 `safe_load` 的数据结构，
   因此只改注释 / docstring / YAML 注释——例如文档路径同步——不算违规）；
2. **因子库只增不删**（`config/factor_library/**`）：新增 `FactorDecl` 允许；删 id 或改既有 id 的
   口径字段（`fn` / `params` / `freq` / `lookback_days` / `equity` / `timing` / `category` / `id`）
   **等价于删除该因子**，历史读数随之不可复现。

两条都靠「读代码看不出来」的方式违规（改一行引擎、改一个 `size_neutralize` 都不会报错），
所以必须变成机械红灯。本脚本就是那个红灯：**纯只读、离线、秒级**。

## 用法

```bash
python scripts/check_auto_research_bounds.py                 # 两段都跑，基线 = main
python scripts/check_auto_research_bounds.py --base HEAD     # 只看本轮未提交改动
python scripts/check_auto_research_bounds.py --verbose       # 打印通过项明细
python scripts/check_auto_research_bounds.py --allow-frozen "用户 2026-11-22 同意修引擎 bug"
```

基线 ref 读取顺序：`--base` > 环境变量 `QUANT_AUTO_BASE_REF` > `main`。

## 例外流程（唯一合法开闸方式）

`--allow-frozen <理由>` 对应 `docs/03_策略研究/自动研究要求.md` §1.3.2 的四步例外流程：用户书面同意 →
前视审查（截断重算反证）→ `test/validation/test_backtest_equivalence.py`（**禁 `--regen`**）→
台账留痕。本脚本只负责把「开了闸」这件事连同理由打印出来，**不替你补齐前四步**。

## 退出码

`0` = 两段都绿；`1` = 有违规（A 段或 B 段）；`2` = 环境异常（不在 git 仓库 / 基线 ref 取不到）。
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: 「禁改」区前缀（相对仓库根）。改动命中任一前缀即 A 段违规。
#: 真身说明见 `docs/03_策略研究/自动研究要求.md` §1.3.1 / §1.9；改这里 = 改禁区定义，属任务 C，须人工 review。
FROZEN_PREFIXES: Tuple[str, ...] = (
    "src/validation/",                                    # 回测引擎 / 成本 / 划段 / WFO / metrics / tuning
    "src/equity_selection/multifactor/s6_backtest/",      # 折内选参编排 + 达标判定
    "test/golden/",                                       # 等价性金标准快照
    "config/validation/backtest/",                        # 成本 / 引擎常量 / 达标阈值真身
    "src/data/contract/",                                 # 存储契约与板块口径
    "src/benchmark/custom/rules.py",                      # 自建指数（基准）规则真身
    "config/benchmark/custom/",                           # 自建指数口径
    "config/equity_candidates/",                          # 候选池口径
)

#: 因子库目录（B 段扫描根）
FACTOR_LIB_DIR = "config/factor_library"

#: 因子声明里**口径字段**（改了 = 等价删除旧因子）。
#: `name` / `notes` 是人读文字，允许改（不影响口径，见 §1.10）。
FROZEN_DECL_FIELDS: Tuple[str, ...] = (
    "id", "category", "lookback_days", "inputs", "fn", "params", "freq", "equity", "timing",
)

#: `timing=TimingSpec(...)` 内部**只有这三项**算口径（改变因子序列本身）。
#: `needs` / `label` / `markets` / `predict_days` 是契约声明，`norm_enabled` / `norm_window` /
#: `winsorize_*` 是预处理口径——补全或修正它们不改变因子值，不算「等价删因子」。
#: （2026-11-25：13 个择时因子从 `@register` 迁到 config 时漏搬 `needs`，导致 close-only
#:  对象可误用 `range_pos`、绝对阈值因子被当分位因子；补声明必须能过守卫。）
FROZEN_TIMING_KW: Tuple[str, ...] = ("category", "params", "direction")

#: `FACTS` 字典里的键（`{因子 id: FactorDecl(...)}`）
DECL_CALL = "FactorDecl"


# --------------------------------------------------------------------------- #
# 一、git 侧：取基线与工作树的文件清单/内容
# --------------------------------------------------------------------------- #
def _git(*args: str) -> Tuple[int, str, str]:
    """跑一条 git 命令，返回 `(returncode, stdout, stderr)`（不抛异常）。"""
    try:
        proc = subprocess.run(["git", "-C", _WS, *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:       # noqa: BLE001
        return 2, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def resolve_base(cli_base: Optional[str]) -> str:
    """基线 ref：`--base` > 环境变量 > `main`。"""
    return (cli_base or os.environ.get("QUANT_AUTO_BASE_REF") or "main").strip()


def changed_files(base: str) -> List[str]:
    """基线以来的改动（工作树未提交 + 已提交到当前分支），仓库相对 POSIX 路径、去重排序。"""
    paths = set()
    for args in (("diff", "--name-only", base),
                 ("diff", "--name-only", base + "...HEAD"),
                 ("ls-files", "--others", "--exclude-standard")):
        code, out, _err = _git(*args)
        if code != 0:
            continue
        for line in out.splitlines():
            line = line.strip().strip('"')
            if line:
                paths.add(line)
    return sorted(paths)


def base_factor_sources(base: str) -> Dict[str, str]:
    """基线里 `config/factor_library/**/*.py` 的源码（`{相对路径: 文本}`）。

    新加的文件在基线里不存在 → 天然视为「纯新增」，不产生删除记录。
    """
    code, out, err = _git("ls-tree", "-r", "--name-only", base, "--", FACTOR_LIB_DIR)
    if code != 0:
        raise RuntimeError("git ls-tree 失败：%s" % (err.strip() or code))
    sources: Dict[str, str] = {}
    for rel in out.splitlines():
        rel = rel.strip().strip('"')
        if not rel.endswith(".py"):
            continue
        code_i, text, err_i = _git("show", "%s:%s" % (base, rel))
        if code_i != 0:
            raise RuntimeError("git show %s:%s 失败：%s" % (base, rel, err_i.strip() or code_i))
        sources[rel] = text
    return sources


def working_factor_sources() -> Dict[str, str]:
    """工作树里 `config/factor_library/**/*.py` 的源码（含未跟踪文件）。"""
    root = os.path.join(_WS, FACTOR_LIB_DIR)
    sources: Dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, _WS).replace(os.sep, "/")
            with open(path, encoding="utf-8") as handle:
                sources[rel] = handle.read()
    return sources


# --------------------------------------------------------------------------- #
# 二、AST 侧：从源码提取 `FACTS = {id: FactorDecl(...)}`
# --------------------------------------------------------------------------- #
def _expr_signature(node: ast.AST, source: str) -> str:
    """把一个 AST 节点折叠成稳定字符串（字面量取 repr，其余取 `ast.dump`）。"""
    try:
        return "lit:" + repr(ast.literal_eval(node))
    except (ValueError, SyntaxError, TypeError):
        return "ast:" + ast.dump(node, annotate_fields=True, include_attributes=False)


def _timing_signature(node: ast.AST, source: str) -> str:
    """`timing=TimingSpec(...)` 的签名：**只取口径 kwargs**（`FROZEN_TIMING_KW`）。

    契约/预处理声明（`needs` / `label` / `markets` / `predict_days` / `norm_*` / `winsorize_*`）
    不参与比较——它们不改变因子值，补全或修正不算等价删因子。
    """
    if isinstance(node, ast.Call):
        kept = {kw.arg: _expr_signature(kw.value, source)
                for kw in node.keywords if kw.arg in FROZEN_TIMING_KW}
        return "timing:" + repr(sorted(kept.items()))
    return _expr_signature(node, source)


def parse_facts(source: str) -> Dict[str, Dict[str, str]]:
    """源码 → `{因子 id: {字段: 签名}}`（只认模块级 `FACTS = {...}` 里的 `FactorDecl(...)`）。

    解析不出来（语法错误 / 没有 FACTS）时返回空 dict —— 那种情况由
    `scripts/check_factor_library.py` 与 smoke 第 1 项报错，本脚本不重复承担。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    facts: Dict[str, Dict[str, str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "FACTS" not in targets or not isinstance(node.value, ast.Dict):
            continue
        for key_node, value_node in zip(node.value.keys, node.value.values):
            if key_node is None or not isinstance(value_node, ast.Call):
                continue
            func = value_node.func
            func_name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if func_name != DECL_CALL:
                continue
            try:
                fid = ast.literal_eval(key_node)
            except (ValueError, SyntaxError):
                continue
            if not isinstance(fid, str):
                continue
            fields: Dict[str, str] = {}
            for kw in value_node.keywords:
                if kw.arg is None:
                    continue
                if kw.arg == "timing":
                    # 只比 category / params / direction；契约与预处理声明不参与
                    fields[kw.arg] = _timing_signature(kw.value, source)
                else:
                    fields[kw.arg] = _expr_signature(kw.value, source)
            facts[fid] = fields
    return facts


def all_facts(sources: Dict[str, str]) -> Dict[str, Tuple[str, Dict[str, str]]]:
    """多份源码 → `{因子 id: (所在文件, 字段签名)}`（跨文件合并，id 唯一性由因子库自检兜）。"""
    merged: Dict[str, Tuple[str, Dict[str, str]]] = {}
    for rel, text in sources.items():
        for fid, fields in parse_facts(text).items():
            merged[fid] = (rel, fields)
    return merged


# --------------------------------------------------------------------------- #
# 三、B 段：因子库「只增不删」比对（纯函数，可直接单测）
# --------------------------------------------------------------------------- #
def compare_factor_library(base_sources: Dict[str, str],
                           cur_sources: Dict[str, str]) -> Dict[str, List[str]]:
    """对比基线与工作树的因子库，返回三类问题。

    参数
    ----
    base_sources, cur_sources
        `{仓库相对路径: 源码文本}`。前者来自 git 基线，后者来自工作树。

    返回
    ----
    `{"removed": [...], "modified": [...], "added": [...]}`：

    * `removed`：基线有、工作树没有的**因子 id**（含整份类别文件被删）；
    * `modified`：同 id 的**口径字段**发生变化（`FROZEN_DECL_FIELDS`；`name` / `notes` 变动不算）；
    * `added`：工作树新增的 id（**不是错误**，只做信息登记）。

    只判「删除 / 修改」为违规；`added` 恒为合法（只增不删的本意）。
    """
    base = all_facts(base_sources)
    cur = all_facts(cur_sources)

    removed: List[str] = []
    modified: List[str] = []
    added: List[str] = []

    for fid, (base_file, base_fields) in sorted(base.items()):
        if fid not in cur:
            removed.append("%s（基线在 %s）" % (fid, base_file))
            continue
        cur_file, cur_fields = cur[fid]
        diffs = []
        for field in FROZEN_DECL_FIELDS:
            before = base_fields.get(field, "<缺字段>")
            after = cur_fields.get(field, "<缺字段>")
            if before != after:
                diffs.append(field)
        if diffs:
            modified.append("%s（%s，字段 %s）" % (fid, cur_file, " / ".join(diffs)))

    for fid in sorted(cur):
        if fid not in base:
            added.append("%s（%s）" % (fid, cur[fid][0]))
    return {"removed": removed, "modified": modified, "added": added}


# --------------------------------------------------------------------------- #
# 四、A 段：冻结区 diff
# --------------------------------------------------------------------------- #
def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """就地剥掉模块 / 类 / 函数 / 异步函数的 docstring（行内注释本就不入 AST）。"""
    holders = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if not isinstance(node, holders):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return tree


#: 文档路径（含分区前缀与文件名）。判语义时整体归一化为 `docs/<DOC>.md`：
#: 纯文档拆分 / 改名属文档重构，
#: 不应被判成框架改动；路径之外的文本变化照旧判红。
_DOC_PATH_RE = re.compile(r"docs/[^\s`'\"）)、]+?\.md")


def _py_semantics(source: str) -> Optional[str]:
    """源码 → 剥掉全部 docstring、并把字符串常量里的文档路径归一化后的 AST 摘要。

    `None` = 解析失败。归一化只吃掉 `docs/[分区/]xxx.md` 这一段，其余文本变化照旧判红。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    _strip_docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = _DOC_PATH_RE.sub("docs/<DOC>.md", node.value)
    return ast.dump(tree, annotate_fields=True, include_attributes=False)


def _yaml_semantics(source: str) -> Optional[Tuple[bool, object]]:
    """YAML 文本 → `(是否可解析, 数据)`；注释与排版不影响数据。"""
    try:
        import yaml
    except ImportError:                      # pragma: no cover - .venv 恒有 pyyaml
        return None
    try:
        return True, yaml.safe_load(source)
    except yaml.YAMLError:
        return False, None


def _semantics_unchanged(base: str, path: str) -> bool:
    """冻结区文件的**代码 / 配置语义**是否未变（只改了注释、docstring、YAML 注释）。

    判据（2026-11-23 起，取代「字节 diff 非空即红」）：
    * `.py`：剥掉模块 / 类 / 函数 docstring 后的 AST 完全相等 → 放行（行内注释不入 AST，天然忽略）；
    * `.yaml` / `.yml`：`yaml.safe_load` 的**数据结构**相等 → 放行（注释与排版不计）；
    * 其它后缀、或解析失败、或基线里不存在该文件 → 不放行（保守判红）。
    """
    code, before, _err = _git("show", "%s:%s" % (base, path))
    if code != 0:
        return False
    try:
        with open(os.path.join(_WS, path), encoding="utf-8") as handle:
            after = handle.read()
    except OSError:
        return False
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".py":
        old, new = _py_semantics(before), _py_semantics(after)
        return old is not None and old == new
    if suffix in (".yaml", ".yml"):
        old, new = _yaml_semantics(before), _yaml_semantics(after)
        if old is None or new is None:
            return False
        return old[0] and new[0] and old[1] == new[1]
    return False


def frozen_prefix_hits(changed: List[str]) -> List[str]:
    """只按前缀筛出冻结区文件（纯函数，不读 git；供自检与 `--verbose` 复用）。"""
    hits: List[str] = []
    for path in changed:
        if any(path.startswith(prefix) for prefix in FROZEN_PREFIXES) and path not in hits:
            hits.append(path)
    return hits


def frozen_hits(changed: List[str], base: str) -> List[str]:
    """改动清单里命中「禁改」前缀、且**代码 / 配置语义有变**的条目（保序去重）。

    只改注释、docstring、YAML 注释（文档路径同步属此类）不算违规：它们不参与执行、
    改不了读数与判据。真实逻辑改动仍照旧判红。
    """
    hits: List[str] = []
    for path in frozen_prefix_hits(changed):
        if _semantics_unchanged(base, path):
            continue
        hits.append(path)
    return hits


# --------------------------------------------------------------------------- #
# 五、入口
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="自动研究边界守卫：回测框架禁改 + 因子库只增不删"
                "（规则见 docs/03_策略研究/自动研究要求.md §1.3 / §1.9）")
    parser.add_argument("--base", default=None,
                        help="对比基线 ref（缺省取环境变量 QUANT_AUTO_BASE_REF，再缺省 main）")
    parser.add_argument("--verbose", action="store_true", help="打印通过项明细")
    parser.add_argument("--allow-frozen", metavar="理由", default=None,
                        help="已知例外开闸：仅在已走完 docs/03_策略研究/自动研究要求.md §1.3.2 四步例外流程后使用")
    args = parser.parse_args(argv)

    code, _out, _err = _git("rev-parse", "--is-inside-work-tree")
    if code != 0:
        print("[bounds] 不在 git 仓库内，跳过边界守卫", file=sys.stderr)
        return 2

    base = resolve_base(args.base)
    code, _out, _err = _git("rev-parse", "--verify", base + "^{commit}")
    if code != 0:
        print("[bounds] 取不到基线 ref %r：用 --base <ref> 或设置 QUANT_AUTO_BASE_REF"
              "（缺省 main）" % base, file=sys.stderr)
        return 2

    problems: List[str] = []

    # ---- A 段：冻结区 ----
    changed = changed_files(base)
    prefix_hits = frozen_prefix_hits(changed)
    hits = frozen_hits(changed, base)
    if hits and args.allow_frozen:
        print("[bounds] A 段开闸：%d 个冻结区文件被允许改动，理由 = %s"
              % (len(hits), args.allow_frozen))
        print("         ⚠️ 必须已走完 docs/03_策略研究/自动研究要求.md §1.3.2 四步：用户同意 / 前视审查 / "
              "等价性对拍（禁 --regen） / 台账留痕")
        for path in hits:
            print("         · %s" % path)
    elif hits:
        problems.append("A 段 · 回测框架禁改：以下 %d 个冻结区文件被改动 →\n%s"
                        % (len(hits), "\n".join("           - %s" % p for p in hits)))
    elif args.verbose:
        print("[bounds] A 段 OK：基线 %s 以来冻结区前缀命中 %d 个，全部只是注释 / docstring / "
              "文档路径变化（语义未变；共 %d 个改动文件）"
              % (base, len(prefix_hits), len(changed)))

    # ---- B 段：因子库只增不删 ----
    try:
        base_sources = base_factor_sources(base)
        cur_sources = working_factor_sources()
    except (RuntimeError, OSError) as exc:                       # noqa: BLE001
        print("[bounds] 读取因子库失败：%s" % exc, file=sys.stderr)
        return 2
    result = compare_factor_library(base_sources, cur_sources)
    if result["removed"]:
        problems.append("B 段 · 因子库只增不删：以下 %d 个因子 id 被删除（等价于删口径） →\n%s\n"
                        "           修法：恢复旧 id 原样不动，新口径另起 id（见 §1.10）"
                        % (len(result["removed"]),
                           "\n".join("           - %s" % x for x in result["removed"])))
    if result["modified"]:
        problems.append("B 段 · 因子库只增不删：以下 %d 个因子 id 的**口径字段**被改动 →\n%s\n"
                        "           修法：恢复原字段，新口径另起 id（见 §1.10）"
                        % (len(result["modified"]),
                           "\n".join("           - %s" % x for x in result["modified"])))
    if args.verbose and not (result["removed"] or result["modified"]):
        print("[bounds] B 段 OK：基线 %d 个因子 / 工作树 %d 个因子，新增 %d 个，无删除无改动"
              % (len(all_facts(base_sources)), len(all_facts(cur_sources)),
                 len(result["added"])))
        for item in result["added"]:
            print("         + %s" % item)

    if problems:
        print("[bounds] ✗ 自动研究边界违规（规则唯一真身：docs/03_策略研究/自动研究要求.md §1.3 / §1.9）")
        for item in problems:
            print("  " + item)
        return 1

    print("[bounds] ✓ 自动研究边界通过（基线 %s：无冻结区改动；因子库只增不删）" % base)
    return 0


if __name__ == "__main__":
    sys.exit(main())
