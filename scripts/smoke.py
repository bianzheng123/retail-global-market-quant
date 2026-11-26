# -*- coding: utf-8 -*-
"""集成 smoke：语法 + import + 文档锚点一致性体检，默认纯离线（不调 tushare、不联网）。

📌 文档同步点: docs/02_开发infra/开发工作流.md（集成会话第 4 步调用本脚本）

用法：
  # 集成会话合并后、push 之前必须跑，不通过就停下修
  /home/bianzheng/dev_environment/retail-ashare-quant/.venv/bin/python scripts/smoke.py

  # 看逐项明细
  .venv/bin/python scripts/smoke.py --verbose

  # 追加数据源联网抽验（第 5 项）
  .venv/bin/python scripts/smoke.py --network

检查项：
  1) 语法：src/ 下全部 .py 跑 ast.parse
  2) import：关键公共模块与 config 逐个 import（子进程隔离，避免污染 sys.path）
  3) 文档锚点：脚本「文档同步点」↔ 目标文档 DOC-ANCHOR 双向一一对应
     （2026-11-23 手册三分后按「允许集合」校验：`src/equity_selection/**` / `src/timings/` / `src/inference/` /
      `src/validation/` 等可指向 `docs/` 中的对应篇——`03_策略研究/训练_*.md` / `01_运维/运维与运行手册` / `02_开发infra/模块_*.md`；
      `src/data/` 只允许 `docs/01_运维/数据_数据集清单_目录级.md`。选定后按声明文档分组双向比对）
  4) 数据台账：docs/01_运维/数据_数据集清单_目录级.md 的 DATA-ANCHOR ↔ data/ 实际目录/文件 ↔ src/data 取数脚本
  5) 关键产物空值断言：扫 IC / 粗筛 / 复现回测的关键 json/csv，出现「全 0 / 全空」即判失败
     （2026-10-26 加。历史上 IC 报告三因子 n=0、alpha101 粗筛 83/83 n_days=0 都是静默产出，无人察觉）
  6) 数据源抽验：新浪/东财 vs 本地 kline（联网，仅 --network 时执行，断网降级跳过）
  7) **（已下线 2026-11-11）** keep 重合检查：`experiment/` 已是零脚本红线，`experiment/keep/`
     下不存在 `.py`，「重复实现 / 互相 import / 跨实验引用」已无检查对象。**项号保留不复用**
     （`docs/` 与 `CODEBUDDY.md` 有数十处「smoke 第 N 项」引用，重排会让它们静默错位）。
  8) 零脚本目录：experiment/ 与 predict/ 下不允许任何 .py/.ipynb
     （参数只走 train.yaml，线上策略只放交付物，逻辑一律在 src/）
  9) 等价校验自测：**内联**自测 `src/common/util/io/panel_diff.py`（原 `check_pool_equivalence.py --self-test`
     已随脚本下线，改为合成数据断言：NaN 等价 / 值变必修判差异 / 缺键不算差异）
 10) train.yaml 模板同步：experiment/keep/train_template/equity_selection/ 的字段 ⟷ src/ 里的 `*_cfg.get` 双向核对
     （2026-10-28 加。模板是 train.yaml 的字段字典，改了字段忘了同步 → 这里红）
 11) 股票池时效：board_pools/cn_*（A 股）必须跟到最新市值日、开板后无空日、成分有变动、
     抽样无「上市前/退市后/ST 期内」成分、cn 四板块 == universe_cn（委托 check_pool_freshness.py）；
     us_*/hk_* 是清单快照池，只校验非空
     （2026-10-28 加。此前主板池没有生成者、文件冻结在 20261026 却无人察觉）
 12) 宽表分片体检：跑 check_wide_store.py --fast（新鲜度 / 日轴 / 列集合 / 元数据一致）
 13) scripts/ 白名单：只允许长期运维/校验脚本（当前 14 个 py + run_daily.sh，清单即下方 SCRIPTS_ALLOWED_PY）。
     研究/探针/消融上提 src/、参数写 train.yaml 网格、一次性脚本用完即删
     （2026-10-31 加。scripts/ 曾从 4 个膨胀到 35 个，因为不参与锚点扫描 → 塞脚本不变红）
 14) research/ 依赖边界：允许研究专属脚本，但只准 import src/ —— 禁 import experiment/predict、
     禁跨 research 目录互相 import（2026-11-01 加。「任务三类分流」把探索研究单列为 research/，
     研究脚本必须有边界，否则研究会把实验的结果当输入，结论不可复现）
 15) 因子目录一致性：`factors/` 下模块清单与文档/库登记一致（委托 check_factor_catalog）
 16) **src/ 禁 CLI**：`src/**/*.py` 不允许 `import argparse` / 读 `sys.argv` / 模块级
     `if __name__ == "__main__"`（白名单为空）。全项目入口只有根 `train.py` / `test_model.py` /
     `predict.py` / `test/`（测试与自检）与
     `scripts/`（长期运维）；`src/` 只留可 import 的库函数
     （2026-11-02 加。此前 44 个 src 文件各带一个 main()，同一件事有三四种跑法，
     且自检代码混在业务模块里，谁都能在 src 里新开一个命令行入口）
 17) **src/ 禁「入口壳函数」**：模块级不许出现 `def run(` / `def run_job(` / `def run_cli(` /
    `def main(`（类方法不算，如 `BacktestEngine.run` / `BacktestEngine.run`）。这类函数只做
    「参数默认值 + 分派 + print + 返回码」，属于入口层，一句话就能搬进 `scripts/*.py` /
    `test/*.py`；留在 src 会导致「同一个动作两套默认值」
 20) 因子面板尾部健康：全部注册因子的面板在最近若干交易日不得**整行为空**
     （委托 `check_factor_panels.py --panels-only --strict`）
     （2026-11-07 加。因子面板构建早于当天行情落盘时，尾部几天会被写成整行 NaN，
     而「日期区间已覆盖」的判定让缺陷永久冻结 —— 实测 `f_bp` 冻结 4 个交易日，
     在 smallFreeCapLiq 池月末采样口径下把 2026 年缺失率从 0.4% 放大到 10.57%，
     并被误判成「数据源太差」。本项让它下次直接变红而不是靠人事后发现）

 21) 数据集注册表一致性：`data.sources.dataset_registry.validate()`（入口可 import / keyword-only /
     参数与登记一致 / 返回 `FetchResult` / 每个数据集恰好一条 primary / 每个取数模块都被登记 /
     锚点逐字一致 / 取数模式合法且 lazy 条目能落到水位键上）
 22) 触发声明一致性：`predict/trigger.yaml` ⇄ `deploy/systemd/*.unit` 逐字段比对
     （OnCalendar / Unit / ExecStart 参数 / Persistent / AccuracySec / RandomizedDelaySec /
     TimeoutStartSec / Nice / 日志路径），并反向检查没有未被声明的 `quant-inference-*`
     （2026-11-12 加。触发事实原先散在 timer 的时点、service 的 ExecStart 与 predict.py 的
     「无参 = 唯一策略」三处，漏改的表现是当天不出信号或按旧时点跑——线上静默漂移）
 23) test/ 目录合规：根级 `test/*.py` 只允许 `TEST_ROOT_ALLOWED_PY` 六个入口；子目录
     `test/**/*.py` 只能 `test_*.py`（run_all 直跑自检）/ `case_*.py`（pytest）/ `conftest.py` /
     `_*.py`（冻结对拍与生成器）；     `test/**` 只入库测试资产（`.py` / README / `.gitkeep` /
     `golden|fixtures` 快照 / `cli/samples` 三份样例 yaml），运行产物一律不许入库
     （2026-11-13 加。2026-11-07 的批量提交把 4 个一次性报告/校验脚本塞进 `test/`，
     它们文件名不以 `test_` 开头 → 天然躲过 `run_all.py` 收集，谁都没发现；
     `test/cli/samples/` 下还沉积了一批真跑样例的 config 快照 / 结果表 / HTML）
 24) 实验目录台账一致性（2026-11-19 起三级 `experiment/keep/<主题>/<实验>/`）：三级索引分处三个位置 ——
     `experiment/keep/README.md` 的 `KEEP-LEDGER:ALIVE` 表第 1 列（主题）/ 第 2 列（实验）⇄ 磁盘
     `主题` 与 `主题/实验` 双向比对；同文件的 `KEEP-LEDGER:DELETED-INDEX` 表第 2 列 = 台账文件路径
     （第 1 列 `—` = 根级 `experiment/keep/失败台账.md`，其余 `<主题>/失败台账.md`），必须与磁盘集合
     完全一致；各台账的 `KEEP-LEDGER:DELETED` 表第 2 列（可带 `主题/` 前缀）只校验「该名字不在磁盘任何一层」，
     跨文件重名亦判红；**主题目录名必须符合 `[选股|择时]-[单一市场]-[策略类型](-后缀)*`**（2026-11-25 加）
     （主题有磁盘无、主题有文档无、实验有磁盘无、实验有文档无、台账缺块/漏登记、已删区出现存活目录、
     主题名不合规，均判红）
     （2026-11-13 加，2026-11-19 随多级索引改多文件。`experiment/` 除 `keep/` 外不入库、删了没出处，
     台账就是唯一的「试过什么 / 为什么不通」记录；此前已漂移过一次——台账写
     `A股_低流动池_小市值单因子_宽度闸门_周频10只_7折` 已删，磁盘上还在）
 25) 线上交付物候选域：`predict/*/predict.yaml` 必须显式写 `stock_candidates`（market + boards +
     filters；`method: index` 只允许 start/end）且能被 `parse_spec` 解析。
     候选域是推理侧唯一选股域（逐日 PIT 成员，条件取 t-1），缺块会被各线默认树补成「全市场」，
     等于无声扩大选股范围（2026-11-13 加；对应 `EquityCandidates.members` + 策略层断言）

 26) 池/指数配置职责边界：`config/equity_candidates/*.yaml` 只写池字段、`config/benchmark/custom/*.yaml`
     只写池+加权（禁写池字段与 `end`），两处不许互相顶替（2026-11-13 拆层）。
 27) `__all__` 一致性 / 包内 import 名存在性等结构性校验（见各自函数 docstring）。
 28) 研究可复现性：每个研究单元自带可跑代码与真实可达的复现入口（`research/keep/小市值低流动性因子研究/**`）。
 29) **自动研究边界**（2026-11-22）：委托 `scripts/check_auto_research_bounds.py` ——
     ① 回测框架禁改（冻结区 diff 非空即红）；② 因子库只增不删（删 id 或改既有 id 的口径字段即红）。
     规则唯一真身 = `docs/03_策略研究/自动研究要求.md` §1.3 / §1.9；基线 ref 缺省 `main`（`QUANT_AUTO_BASE_REF` 可覆盖），
     基线不可用时跳过并打印提示（环境问题不该让 smoke 变红）。
     30) `docs/` 结构守卫：三册零跨册引用 + 根白名单 + 导航层 `00_地图/` 与 `src/` 子篇白名单
      （子目录文档只能指向同册兄弟篇 + 根篇 + 导航层 + 仓库路径）
     31) docs 索引可达性（2026-11-25）：`docs/**/*.md` 每篇都必须从根 `AGENTS.md` 沿引用到达
      （`AGENTS.md` → `docs/README.md` → 篇目表或 §五 具体条目），否则报「孤儿文档」；
      反向校验 `docs/docs篇目.md` 不得有指向已删/改名文件的死条目
     32) src 目录地图一致性（2026-11-25）：`docs/00_地图/src/*.md` 的文件树 ↔ 磁盘逐路径比对
      （存在性 + 文件/目录完备性；结构变更没同步文档即红，规则见根 `AGENTS.md`「`src/` 结构变更纪律」）

     任一项失败即以退出码 1 结束，供集成会话判定「未修复不许 push」。
"""
import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(_WS, "src")
#: 基础层（2026-11-11 用户决议：util + common.factor_operator 收进 common/）
COMMON = os.path.join(_WS, "src", "common")
UTIL = os.path.join(SRC, "common", "util")
FACTOR_OPERATOR = os.path.join(SRC, "common", "factor_operator")
#: 策略层（三条权益选股线并列，彼此零 import）
EQUITY_SELECTION = os.path.join(_WS, "src", "equity_selection")
FACTOR = os.path.join(SRC, "equity_selection", "multifactor")          # 多因子
EARNINGS = os.path.join(SRC, "equity_selection", "earnings_event")     # 财报事件
INDEX_STRATEGY = os.path.join(SRC, "equity_selection", "index")        # 大盘/单指数（薄编排）
#: 中立层
BENCHMARK = os.path.join(_WS, "src", "benchmark")   # 指数怎么造（Index 类 / 算法 / 数据源 / 注册表 / 建池）
#: 多因子监控子包（2026-11-23 从 `src/monitor/` 归位）：训练侧旁路发射 + 本地看板读取；
#: **不是顶层层**，锚点扫描已包含在 `FACTOR` 的递归范围里，这里只用于第 19 项「零本地依赖」守卫。
MONITOR = os.path.join(FACTOR, "monitor")
TIMING = os.path.join(_WS, "src", "timings")        # 单资产择时（s1~s7 + SingleAssetTiming）
DATA = os.path.join(_WS, "src", "data")             # 采集层（按数据源分目录）
EQUITY_CANDIDATES = os.path.join(_WS, "src", "equity_candidates")   # 股票集合（声明解析 + 抓数 + 成分股）
INFERENCE = os.path.join(_WS, "src", "inference")   # 统一推理编排层（2026-11-07）
SEL_CONFIG = os.path.join(SRC, "equity_selection", "config")   # 策略层公共输入契约（2026-11-12）
SEL_IO = os.path.join(SRC, "equity_selection", "io")           # 策略层公共输出契约（2026-11-12）
#: 训练流程三段式（2026-11-14）：数据集获取 + 切分/样本/策略契约（后三者在中立层 `validation/`）
SEL_COLLECT = os.path.join(SRC, "equity_selection", "collect")
VAL_EVAL_UNIT = os.path.join(SRC, "validation", "eval_unit")
VAL_SPLIT = os.path.join(SRC, "validation", "split")
VAL_SUMMARY = os.path.join(SRC, "validation", "summary.py")
VAL_FOLDER = os.path.join(SRC, "validation", "experiment_folder.py")
VAL_TUNING = os.path.join(SRC, "validation", "tuning", "tuning.py")
VAL_BACKTEST = os.path.join(SRC, "validation", "backtest", "backtest.py")
VAL_WFO = os.path.join(SRC, "validation", "wfo", "wfo.py")
VAL_SELECT_SPEC = os.path.join(SRC, "validation", "tuning", "select_spec.py")
VAL_TIMING_POS = os.path.join(SRC, "validation", "backtest", "timing.py")
VAL_SPLIT_SPEC = os.path.join(SRC, "validation", "split", "split_spec.py")
VAL_BT_SPEC = os.path.join(SRC, "validation", "backtest", "backtest_spec.py")
VAL_EXEC_MODEL = os.path.join(SRC, "validation", "backtest", "execution_model.py")
VAL_FIELD_SPEC = os.path.join(SRC, "validation", "tuning", "field_spec.py")
VAL_GRID = os.path.join(SRC, "validation", "tuning", "grid_detect.py")   # 形态判定（参数字典 → 是否网格）
STRUCTS = os.path.join(SRC, "structs")            # 契约层（Strategy / StrategyManager / Selection）
RENDERING = os.path.join(_WS, "src", "rendering")   # 渲染中立层（原 report_kit，2026-11-11 按格式分 html/email）
REND_RENDERING = os.path.join(SRC, "rendering", "rendering.py")       # 渲染门面（声明式 payload → HTML）
VALIDATION = os.path.join(_WS, "src", "validation")  # 验证/回测域（2026-11-11 回测并入）
SCRIPTS = os.path.join(_WS, "scripts")
RESEARCH = os.path.join(_WS, "research")   # 探索研究（允许专属脚本，边界见第 14 项）
#: 文档按行为拆成多篇（2026-11-24）：受管脚本的 `📌 文档同步点` 指向其中**一篇**，
#: 每个代码域允许一个**文档集合**（见 `SCAN_ROOTS`）。篇名常量见下，改篇名只改这里。
DOCS_ROOT = os.path.join(_WS, "docs")
RUN_CFG = os.path.join(DOCS_ROOT, "01_运维", "训练运行_配置与执行命令.md")
RUN_POOL = os.path.join(DOCS_ROOT, "01_运维", "训练运行_建池与因子面板.md")
RUN_FILTER = os.path.join(DOCS_ROOT, "01_运维", "训练运行_筛选与合成.md")
RUN_BT = os.path.join(DOCS_ROOT, "01_运维", "训练运行_回测与交付.md")
RUN_ENGINE = os.path.join(DOCS_ROOT, "01_运维", "训练运行_回测引擎与配置.md")
RUN_EARN = os.path.join(DOCS_ROOT, "01_运维", "训练运行_择时与财报事件.md")
RUN_CMD = os.path.join(DOCS_ROOT, "01_运维", "校验与命令速查.md")
RUN_DOCS = (RUN_CFG, RUN_POOL, RUN_FILTER, RUN_BT, RUN_ENGINE, RUN_EARN, RUN_CMD)
MANUAL_OPS = os.path.join(DOCS_ROOT, "01_运维", "运维与运行手册.md")   # 运行链 / 定时任务 / 部署 / 看板
MOD_MAIN = os.path.join(DOCS_ROOT, "02_开发infra", "模块_执行总览与选股链路.md")  # 入口总账 + s3/s4/s5
MOD_BT = os.path.join(DOCS_ROOT, "02_开发infra", "模块_回测配置与因子面板.md")    # s6 / config / validation / 面板
MOD_FRAME = os.path.join(DOCS_ROOT, "02_开发infra", "模块_策略框架与择时.md")     # Stage 框架 + timings
INDEX_DOCS = (MOD_MAIN, MOD_BT, MOD_FRAME)
MANUALS = RUN_DOCS + INDEX_DOCS + (MANUAL_OPS,)
#: 数据册（采集脚本小节 + 数据集条目的 DOC-ANCHOR 宿主）
DATA_COLLECT_A = os.path.join(DOCS_ROOT, "01_运维", "数据_采集手册_编排与存储.md")
DATA_COLLECT_B = os.path.join(DOCS_ROOT, "01_运维", "数据_采集手册_数据源.md")
DATA_LIST_DIR = os.path.join(DOCS_ROOT, "01_运维", "数据_数据集清单_目录级.md")
DATA_DOCS = (DATA_COLLECT_A, DATA_COLLECT_B, DATA_LIST_DIR)
ANCHOR_DOCS = MANUALS + DATA_DOCS
KEEP_DIR = os.path.join(_WS, "experiment", "keep")                          # 唯一入库的实验目录
KEEP_LEDGER = os.path.join(KEEP_DIR, "README.md")                           # 实验目录台账（第 23 项）

#: 因子研究主题目录（第 28 项：可复现性校验的扫描根）
FACTOR_RESEARCH = os.path.join(RESEARCH, "keep", "小市值低流动性因子研究")

#: 第 28 项白名单：**转引目录已全部删除**（2026-11-22 用户决议「把转录的删掉」）。
#: `01`/`07`/`08`/`09` 四个只有 README 的指针目录已 `git rm`——它们的正本（`小市值低流动性因子研究/`
#: 与 `其他/` 下的代码与 `doc/`）早已入库且可跑，指针本身不产生读数、也不含独有信息
#: （已逐条核对：07 的六口径定义、08 的四条判据、09 的描述性结论、01 的重启条件与「不要再做」
#: 全部在各自正本 README 里）。保留空集合是为了不让「只做转引」成为逃过判据 1 的后门。
REPRO_POINTER_DIRS = set()

#: 第 28 项白名单：原本两项（`54` / `55`）因逐折 CSV 输入已删而豁免。
#: **2026-11-23 目录缩减后两者目录已整体删除**（结论分别被 `56` 推翻 55、`63` 复验 54 的因果链覆盖），
#: 白名单清空。保留空集合语义：不放宽判据 1。
REPRO_UNRECOVERABLE = set()

#: 第 28 项白名单：**无代码的外部素材单元**——只有一份 README（数据可得性分级表），
#: 既不产读数也没有可跑的复现入口，按 `research/keep/README.md` §四 属「非研究条目」，
#: 但作为外部素材留在主题内。逐名登记，不放开「只有 README 就能过」的通用后门。
REPRO_NON_CODE_DIRS = {"小市值方案影响因素"}

# 锚点扫描根 -> (相对路径基准, **允许的目标文档集合**)。**锚点基准统一为 `src/`**（2026-11-11）：
# 以前选股线用「相对 src/factor_stock_selection/」、其余用「相对 src/」，两套基准在跨域迁移时
# 必然漂移（同一个文件写两种路径）；改名后统一成一套，`grep DOC-ANCHOR` 直接就是 src 相对路径。
#
# 2026-11-23 手册三分后：原 `量化策略手册.md` 已删，拆成「训练与配置 / 运维与运行 / 入口与模块总账」。
# 原手册按**流程顺序**组织，因此同一个代码域会同时命中多篇（如 multifactor 既有 §1.1 逐模块小节，
# 也有 §9 财报线小节与 predict 运行侧小节）——所以第三项从「单一文档」改成「允许集合」：
# 脚本 docstring 声明其中之一即可，校验按**声明文档**分组双向比对。域约束靠「集合」保留（如
# `src/data/` 只允许台账）。
#   src/equity_selection/multifactor/     -> 总账（§1.1 逐模块）/ 训练（第 3/4/9 节）/ 运维（predict 侧）
#   src/equity_selection/earnings_event/  -> 总账（§1.1）/ 训练（第 9 节）
#   src/equity_selection/index/           -> 总账（§1.1）/ 训练（第 10 节，method: index）
#   src/benchmark/                        -> 训练（基准/对照组）
#   src/timings/                          -> 总账（§1.1 择时框架）/ 训练（第 10 节）
#   src/data/                             -> docs/01_运维/数据_数据集清单_目录级.md（数据采集）
#   src/equity_candidates/                -> 训练（第 3 节 股票集合）
#   src/inference/                        -> 运维（统一推理层）/ 总账（§1.1）/ 训练（少量）
# experiment/ 下没有脚本（实验零脚本规则，见第 8 项检查），因此不参与锚点扫描。
# 注：`src/common/` 暂不要求锚点（基础设施，文档小节按需人工同步），
#     不放进 SCAN_ROOTS 就不会误报；要纳入就同时给全部模块补锚点。
SCAN_ROOTS = [(FACTOR, SRC, MANUALS), (DATA, SRC, DATA_DOCS),
              (EARNINGS, SRC, (MOD_FRAME, MOD_MAIN, RUN_EARN)),
              (EQUITY_CANDIDATES, SRC, (RUN_POOL,)),
              # 策略层公共输入/输出契约（2026-11-12）：三条线共用的配置解析与产物落盘
              (SEL_CONFIG, SRC, (MOD_BT, MOD_MAIN, RUN_CFG)), (SEL_IO, SRC, (MOD_MAIN, MOD_BT)),
              (BENCHMARK, SRC, (RUN_POOL,)),
              (INDEX_STRATEGY, SRC, (MOD_FRAME, MOD_MAIN, RUN_EARN)),
              (TIMING, SRC, (MOD_FRAME, RUN_EARN, RUN_CFG)),
              (INFERENCE, SRC, MANUALS),
              # 训练流程三段式（2026-11-14）：数据集获取 + 切分/样本/策略契约
              # （`validation/split/core.py` 是切分算法库件，按相对路径进 `_ANCHOR_SKIP`）
              (SEL_COLLECT, SRC, (MOD_FRAME,)),
              (VAL_EVAL_UNIT, SRC, (MOD_BT, RUN_CFG)),
              (VAL_SPLIT, SRC, (MOD_BT, MOD_MAIN, RUN_CFG)),
              # 契约层（2026-11-15）：Strategy / StrategyManager 的接口定义在 structs/
              (STRUCTS, SRC, (RUN_CFG, MOD_FRAME)),
              # 评估域按**文件**登记（2026-11-15）：摘要是评估产物，散落在 validation/ 根下
              (VAL_SUMMARY, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_FOLDER, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_TUNING, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_BACKTEST, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_WFO, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_SELECT_SPEC, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_TIMING_POS, SRC, (MOD_BT, MOD_FRAME)),
              (VAL_SPLIT_SPEC, SRC, (MOD_BT, RUN_CFG)),
              (REND_RENDERING, SRC, (MOD_MAIN, MOD_BT, MOD_FRAME)),
              (VAL_EXEC_MODEL, SRC, (MOD_BT, RUN_CFG)),
              (VAL_FIELD_SPEC, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_GRID, SRC, (MOD_BT, MOD_MAIN)),
              (VAL_BT_SPEC, SRC, (MOD_BT, MOD_MAIN))]

# scripts/ 白名单（第 13 项校验）：只允许「长期运维 / 校验 / 定时任务」。
# 研究脚本、探针、消融、一次性迁移一律不放这里 —— 能力上提 src/（如 validation/tuning/、s5_composite/fit.py、equity_selection/earnings_event/daily.py），
# 参数写 train.yaml 网格，结论以该实验的 doc/*.html 为准（不写 README），一次性脚本用完即删。
# 新增一张长期运维脚本时，**必须同时**把它加进本白名单（否则第 13 项红）。
SCRIPTS_ALLOWED_PY = {
    "smoke.py",                    # 集成体检入口
    "dev_check.py",                # 开发期梯级体检 L0~L3
    "check_data_doc.py",           # 数据台账双向校验
    "check_train_template.py",  # train.yaml 模板 ⇄ 字段注册表
    "check_factor_library.py",     # 统一因子库：契约/覆盖/能力/双形态一致性/下线清单
    "check_auto_research_bounds.py",  # 自动研究边界：回测框架禁改 + 因子库只增不删（规则见 docs/03_策略研究/自动研究要求.md）
    "verify_factor_validity.py",   # 因子有效性验证（IC/ICIR/t/覆盖率/分层/换手）
    "check_pool_freshness.py",     # 池时效与合法性
    "predict_replay.py",           # 线上推理复现 / 只读查看（原 predict_preview+predict_dry+holdings）
    "predict_holdings.py",         # 线上策略当前持仓 + 与上一期归档的换仓变化（只打印，不发信）
    "fetch.py",                    # 唯一数据入口：手工取数 / 数据层运维 / build（建池+面板+抓数）
    "check_factor_panels.py",      # 因子面板质量巡检（缺失率 / 成因分解 / 尾部健康）
    "check_wide_store.py",         # 宽表分片全量新鲜度/完整性体检（人读表格 / 机读 / 退出码）
    "repair_data.py",              # 数据缺口扫描（--scan，只读）与精准补数（--fill，只补缺口）
    "publish.py",                  # 交付物发布：<实验>/predict.yaml → predict/<策略名>/（人工核对后放行）
    "check_readability.py",        # 注解覆盖率 + 简略变量名残留度量（只读；规范见 docs/02_开发infra/代码可读性与命名规范.md）
    "gauge.py",                    # 小微盘温度计只读看板（四维温度 + 相对强弱 + 历史校准；不接仓位）
    "report_index_family.py",      # 指数择时族级汇总报告（读各档 result/，只转写不重算）
}
SCRIPTS_ALLOWED_SH = {"run_daily.sh"}      # systemd 每日训练入口（不再抓数）
SCRIPTS_ALLOWED_OTHER = set()              # 例如长期运维用的 .yaml（当前无）

# test/ 目录白名单（第 23 项校验）：`docs/02_开发infra/工程与目录约定.md` §1.1 是唯一事实源，本常量是它的机械映射。
# 2026-11-13 加：2026-11-07 的批量提交把 4 个一次性报告/校验脚本塞进 `test/`
# （拆keep_smallFreeCapLiq / 汇总_年化提升 / report_capital_ic / report_factor_ic），它们文件名不以
# `test_` 开头 → 天然躲过 `run_all.py` 收集，谁也没发现；`test/cli/samples/` 下还沉积了
# 一批真跑样例产生的 config 快照 / 结果表 / HTML。本项把「test/ 只放自检 + 已登记入口 + 冻结快照」变机械校验。
TEST_DIR = os.path.join(_WS, "test")
#: test/ 根级允许的 .py：总入口 + 长期运行入口（新增一个入口 = 改这里 + 改文档 §1.1）
TEST_ROOT_ALLOWED_PY = {
    "run_all.py",            # 总入口：递归跑 test_*.py，最后接 pytest test/cli
    "stages.py",             # 训练单步执行（s1~s7）
    "predict_ic.py",         # 推理侧 IC 监控补跑
    "report.py",             # 只重出 HTML 报告（第 7 步重渲染，不写 predict.yaml）
    "extreme_quantile.py",   # 极端分位胜率研究入口（只读探针，见手册 timings 极端分位小节）
}
#: test/ 子目录的 .py 命名：直跑自检 `test_*`，pytest 用例 `case_*`，
#: `_*` 是冻结对拍实现 / golden 生成器（`run_all.py` 不收、pytest 也不收）
TEST_SUBDIR_PREFIX_OK = ("test_", "case_", "_")
TEST_SUBDIR_EXACT_OK = {"conftest.py"}
#: test/ 允许入库的非 .py：测试资产（README/.gitkeep/对拍快照/样例输入），其余视为运行产物
TEST_NONPY_NAMES_OK = {"README.md", ".gitkeep"}
TEST_NONPY_DIRS_OK = {"golden", "fixtures"}          # 一级目录名 → 冻结快照 / 生成器输入
TEST_SAMPLES_ALLOW = {"train.yaml", "predict.yaml", "earnings_train.yaml"}
# 包初始化与各源的 client.py 是库模块，不是可跑脚本，不要求文档锚点；
# spec.py / presets.py 是参数化数据契约（被编排脚本 import），同属库模块；
# equity_selection.multifactor 顶层 7 个因子库文件（ic_engine/factor_engine/s3_single_filter/alpha101/fama/defensive/extended）
# 同为被 import 的库模块，非可跑脚本，不要求文档锚点
#: 整目录跳过（这些目录全部是库模块，无 CLI 入口；改它们必须人工同步文档）
_ANCHOR_SKIP_DIRS = ("equity_selection/multifactor/factors/",)

_ANCHOR_SKIP = {"__init__.py", "client.py", "spec.py", "presets.py",
                # 择时取数层小表（纯常量：期货通道表 / 美债序列名单），无独立过程
                "timings/factors/tables.py",
                # 契约层的公共选股块（纯 dataclass，无独立过程；口径写在 strategy.py 小节）
                "structs/strategy/strategy_spec.py",
                # 2026-11-14 训练流程三段式：切分算法库件（原 `validation/split/splitter.py` 整体平移，
                # 文档小节写在其执行器 `validation/split/splitter.py` 上；`core.py` basename 会撞车）
                "validation/split/core.py",
                # 纯配置契约（无独立文档小节），按相对路径登记避免与新名 basename 撞车：
                "equity_selection/config/config_contract.py",
                "equity_selection/earnings_event/config_view.py",
                # 采集层契约与注册表（纯库件，无数据集、不写盘；按相对路径登记避免
                # 与 benchmark/registry.py 之类的同名 basename 撞车）
                "data/sources/fetch_contract.py", "data/sources/dataset_registry.py",
                "data/sources/tushare/fields.py",
                # 派生缓存的落盘实现（2026-11-15 从策略线迁入 data/store/）：口径写在台账
                # 2.1c（`cache/screen`）/ 2.1d（`cache/prep`），模块本身无独立小节
                "data/store/screen_cache.py", "data/store/panel_cache.py",
                # 2026-11-25：监控看板的因子只读检视层（读 config 声明 / 因子面板 / IC 缓存，
                # 零写盘、无独立小节；口径写在台账 `cache/factors` 与 `cache/screen` 的「下游」行）
                "data/store/factor_inspect.py",
                # 基准需求推导（2026-11-13）：纯查表函数，被两条策略线的 fetch_request 共用；
                # 口径说明写在 benchmark/registry.py 的小节与 docs/01_运维/训练运行_建池与因子面板.md 第 3 节。
                "benchmark/scope.py",
                # equity_candidates 的纯数据容器（无逻辑、无 CLI；schema/build 各带锚点）
                "equity_candidates/pool_types.py",
                # 多因子监控台的看板服务（2026-11-23；发射器已下沉 common/util/monitor.py）：
                # 其余三件按相对路径登记，避免 basename（store.py / server.py）与别处撞车
                "equity_selection/multifactor/monitor/store.py",
                "equity_selection/multifactor/monitor/proc_scan.py",
                "equity_selection/multifactor/monitor/server.py",
                "ic_engine.py", "factor_engine.py", "screen.py",
                "expression.py", "processor.py", "adapter.py",
                "composite.py", "panel_ops.py",
                # s5_composite/ 包的库模块（2026-11-01 由 lib/composite.py 拆入；唯一可执行入口是
                # s5_s7_report/strategy.py，它带锚点）：因子配权 / 合成面板 / 风险平价数学
                "weights.py", "score_panels.py", "risk_parity.py",
                # 合成阶段实现（库模块，无 CLI）
                "equity_selection/multifactor/s5_composite/compose.py",
                # 筛选基础设施（2026-11-02 按阶段重排）：状态 / 面板 IO / worker 目标 /
                # 混频网格 / 缓存签名；唯一带锚点的入口是 s3_single_filter/screening.py
                # （并行原语 2026-11-08 上提到 src/common/util/parallel.py，不在本扫描域）
                "equity_selection/multifactor/s3_single_filter/state.py",
                "equity_selection/multifactor/s3_single_filter/panel_io.py", "equity_selection/multifactor/s3_single_filter/workers.py",
                "equity_selection/multifactor/s3_single_filter/freq_grid.py", "equity_selection/multifactor/s3_single_filter/payload.py",
                # s4 的收敛执行壳（增量裁决 + 折外确认），带锚点的是 s4_group_filter/group_filtering.py
                "equity_selection/multifactor/s4_group_filter/converge.py",
                "board.py",
                # s6_backtest/ 的库模块（2026-11-11 `tuning/` 解散后：口径常量 / 行情装配），
                # 无独立 CLI 语义；带锚点的是 s6_backtest/{stage,strategy,single,report,aggregate}.py
                "artifact_schema.py", "market.py",
                # s6_backtest/report.py 与 equity_selection/earnings_event/report.py 同名，必须按相对路径登记
                "equity_selection/multifactor/s6_backtest/report.py",
                # equity_selection.earnings_event 的库模块（被 run.py / daily.py import，不是可跑脚本）：
                # data.py = 市场装配层，signals.py = 纯函数信号，report.py = 报告，
                # trend.py = 趋势确认面板（indicators.py 带锚点，见手册 9.4）
                # ⚠️ 2026-11-04 起按**相对路径**登记：`timings/s7_report/report.py` 也有锚点，
                # 用 basename 会把它一起跳过（曾导致「文档锚点无对应脚本」）。
                "equity_selection/earnings_event/signals.py",
                # 板块原语成员表（2026-11-15 从数据层拆回策略侧：要读池表、复用
                # `equity_candidates.resolve`，数据层不得 import 股票集合包）
                "equity_selection/earnings_event/primitives.py",
                # 行情/事件装配（2026-11-15 迁入数据层）：只读已落盘数据集，无独立小节
                "data/store/market_feed.py",
                "equity_selection/earnings_event/report.py", "equity_selection/earnings_event/trend.py",
                # src/timings/ 中立择时框架的库模块（2026-11-02 由选股包上提为中立层；
                # 整包无可执行入口，故全部按库模块跳过锚点）：context.py = 择时上下文与宏观
                # 点-in-time 对齐，vol.py = 波动率预测数学（GARCH/已实现波动/均值回复）
                "context.py", "vol.py",
                # src/benchmark/ 中立基准层（2026-11-12 拆子包）：带锚点的是 registry.py（统一接口与
                # 装配）、official/indexes.py、custom/members.py、custom/build.py；其余按**相对路径**
                # 登记（`indexes.py` / `build.py` / `fetch.py` 在别处同名，basename 会误伤）。
                "benchmark/index.py", "benchmark/returns.py", "benchmark/data_source.py",
                "benchmark/auto_fetch.py", "benchmark/runtime_pool.py",
                "benchmark/official/index_spec.py", "benchmark/official/fetch.py",
                "benchmark/custom/index_spec.py", "benchmark/custom/panel_columns.py",
                "benchmark/custom/guard.py", "benchmark/custom/fetch.py", "benchmark/custom/index_instances.py",
                # src/timings/（2026-11-11 压成 s1~s7）：整包无可执行入口，
                # 除 s6_backtest/runner.py 与 s7_report/report.py（带文档锚点）外全部按库模块跳过。
                "timings/__init__.py",
                "timings/block.py",          # strategy_timings 契约（纯解析/校验，无 CLI）
                "timings/config/__init__.py", "timings/config/params.py", "timings/config/study_types.py",
                # 因子库（2026-11-04 由 s1_candidates/factors.py 拆包，一个类别一个文件）：
                # 整包是纯函数 + 声明，无可执行入口，全部按库模块跳过锚点。
                "timings/factors/__init__.py", "timings/factors/factor_registry.py",
                "timings/factors/trend.py", "timings/factors/momentum.py",
                "timings/factors/volatility.py", "timings/factors/position.py",
                "timings/factors/volume.py", "timings/factors/breadth.py",
                "timings/factors/valuation.py", "timings/factors/macro.py",
                "timings/factors/seasonality.py",
                "timings/s1_candidates/__init__.py", "timings/s1_candidates/candidate_pool.py",
                "timings/s2_preprocess/__init__.py", "timings/s2_preprocess/timing_context.py",
                "timings/s2_preprocess/asset_series.py", "timings/s2_preprocess/normalize.py",
                "timings/s2_preprocess/matrix.py",
                "timings/s3_single_filter/__init__.py", "timings/s3_single_filter/ic.py",
                "timings/s3_single_filter/stability.py", "timings/s3_single_filter/stratify.py",
                "timings/s3_single_filter/turnover.py", "timings/s3_single_filter/stats.py",
                "timings/s3_single_filter/screening.py", "timings/s3_single_filter/evaluate.py",
                "timings/s4_group_filter/__init__.py", "timings/s4_group_filter/collinearity.py",
                "timings/s4_group_filter/fama_macbeth_filter.py",
                "timings/s4_group_filter/group_filtering.py",
                "timings/s5_composite/__init__.py", "timings/s5_composite/weights.py",
                "timings/s5_composite/variants.py",
                # 布尔规则学习器（2026-11-07，`signal: levels` 的逐折学习；纯函数库）
                "timings/s5_composite/rule_learn.py",
                "timings/s5_composite/__init__.py", "timings/s5_composite/rules.py",
                "timings/s5_composite/signals.py",
                # 方案 → 仓位（2026-11-11 从 s7_backtest/runner.py 上移，纯函数库无 CLI）
                "timings/s5_composite/position_plan.py",
                # 布尔表达式内核与多档位表（2026-11-07，纯函数库，无 CLI）
                "timings/s5_composite/expr.py", "timings/s5_composite/levels.py",
                "timings/s6_backtest/__init__.py", "timings/s6_backtest/metrics.py",
                "timings/s7_report/__init__.py", "timings/s7_report/artifacts.py",
                # src/inference/ 四步流程（2026-11-11）：带锚点的是四步模块
                # （s1_fetch / s2_data / s3_strategy / s4_position）与 orchestrator.py；
                # 契约 / 发现 / 登记表加载器 / 落盘 / 渲染都是库模块。
                # 按相对路径登记，避免 basename（contract/report/output）与别处撞名。
                "inference/__init__.py", "inference/contract.py", "inference/discover.py",
                "inference/history.py", "inference/output.py", "inference/report.py",
                "inference/registry.py"}
# board.py 是板块口径契约（数据层库模块，被 import），类比 spec.py/presets.py，不要求文档锚点

# 外部 vendored 仓库不算本项目代码，不要求锚点
_VENDORED_DIRS = {".git"}

_VENV_PY = os.path.join(_WS, ".venv", "bin", "python")
PY = _VENV_PY if os.path.exists(_VENV_PY) else sys.executable


def require_python() -> None:
    """**解释器版本守卫**：低于 3.12 直接退出，别让「解释器太旧」伪装成「代码有 bug」。

    为什么需要：`src/equity_selection/config/config_contract.py` 用了 PEP 695
    （`type Grid[T] = T | list[T]`），本项目 `pyproject.toml::requires-python` 已声明 `>=3.12`。
    用系统 Python 3.10 执行本脚本时，第 1 项（`ast.parse`）会报「语法错误」、第 10 项
    （`check_train_template`）跟着连锁红 —— 两处红都在指着不相干的文件，实际只是用错解释器。

    退出码约定：**2 = 环境不满足**（不会白跑 23 项），**1 = 检查项失败**，便于 CI/人工区分。
    """
    if sys.version_info >= (3, 12):
        return
    cur = "%d.%d.%d" % sys.version_info[:3]
    print("✗ 解释器版本过低：当前 Python %s，本项目要求 >=3.12。" % cur, file=sys.stderr)
    print("  根因：src/equity_selection/config/config_contract.py 用了 PEP 695 "
          "`type Grid[T] = T | list[T]`（仅 3.12+ 可解析），"
          "契约见 pyproject.toml::requires-python。", file=sys.stderr)
    print("  改用：.venv/bin/python scripts/smoke.py   或   uv run python scripts/smoke.py",
          file=sys.stderr)
    raise SystemExit(2)

# 关键模块：改坏就整条链路跑不起来，集成前必须能 import
MODULES = [
    "common.util.gpu",                # CUDA 运行时层（设备/搬运/显存/快速失败）
    "timings.registry",               # 择时策略唯一登记表（2026-11-19）：配置键 → 包装类/实现类
    "timings.strategies.three_stage",  # 三段式择时独立包（2026-11-17）：注册表 / 分派都指向它
    "common.util.io",                 # 跨域 IO 包入口（原子落盘 / parquet 分派 / 日期）
    "common.util.io.parquet_codec",   # parquet 结构编解码（codec_kind 契约唯一真身）
    "common.util.io.panel_diff",      # 产物等价比对原语（第 9 项内联自测的对象）
    "common.util.mail",               # 邮件通知（SMTP，读工作区根 .env）
    "common.util.params",             # 参数表唯一装载器（含仓库根定位：上溯四层）
    "common",                         # 基础层命名空间（只声明分层定位，无 re-export）
    "common.factor_operator",         # 因子筛选算子中立层（选股 / 择时共用；只依赖 numpy/pandas/scipy/util）
    "common.factor_operator.ic_engine",     # IC 数学唯一实现（张量层 / NW-t / 汇总）
    "common.factor_operator.criteria",      # 稳定性判据的期数折算（seg_min_rows / year_min_rows）
    "common.factor_operator.s3_single_filter.stability",     # 行情段 / 年度 / 滚动 IC 稳定性判定
    "common.factor_operator.s3_single_filter.turnover",      # AR1 + 换手门槛
    "common.factor_operator.s4_group_filter.collinearity",  # 相关去重 + VIF
    "common.factor_operator.s4_group_filter.fama_macbeth_filter",   # 残差正交 + 弥散比
    "common.factor_operator.s4_group_filter.folds",         # 自然年滚动折 + 折外确认
    "equity_selection.multifactor.s3_single_filter.ic_engine",
    "equity_selection.multifactor.factors",                  # 因子库（OOP：LIBRARY/Factor/声明）
    "equity_selection.multifactor.factors.runtime.behavior_engine",   # 行为因子引擎
    "equity_selection.multifactor.factors.panels.panel_builder",   # 03 阶段面板构建（进程内）
    "equity_selection.multifactor.s3_single_filter.ic_screen",     # 第 1 步 IC 粗筛判定
    "equity_selection.multifactor.s3_single_filter.stratify",      # 第 3 步分层
    "equity_selection.multifactor.s3_single_filter.fwd_panels",    # 前向收益面板
    "equity_selection.multifactor.s3_single_filter.screening",     # 四步筛选编排（阶段包，import 面必须可加载）
    "equity_selection.multifactor.s6_backtest.run_backtest",   # 回测阶段入口：与 validation.backtest 不同包，绝对导入恒等性检查
    "validation.metrics",        # 绩效 / 交易 / 换手 / 毛收益的唯一实现（2026-11-11 由回测包上提）
    "validation.tuning.rank_rule",  # 定稿排序白名单（原 backtest/select.py）
    "validation.backtest.engine",   # 记账内核入口（BacktestEngine + BacktestResult）
    "validation.wfo",            # 通用滚动验证骨架（折划分 / 方法协议 / 折并行 / 报表）
    "validation.tuning",         # 回测协调器（划分 / 预热归属 / 折循环 / 选参）
    "validation.tuning.split_plan",    # 唯一划分入口（三套切分 + 预热归属 + 折清单）
    "validation.tuning.method",  # 三段行为抽象基类（fit_train / select_valid / evaluate_test）
    "validation.tuning.loop",    # 折循环（逐折执行 / 断点续跑 / 失败隔离 / 样本外拼接）
    "validation.tuning.select",  # 候选空间 + RankPolicy 选优
    "equity_selection.multifactor.s5_composite.fit",       # 折内训练因子组合（筛选→定权→合成）
    "equity_selection.multifactor.s6_backtest.strategy",   # 选股三段行为实现
    "equity_candidates",       # 候选股（股票池）唯一封装：字段解析 + 池构建（策略无关，2026-11-11）
    "equity_selection",         # 策略层命名空间（三条线并列，彼此零 import）
    "equity_selection.config",  # 策略层公共输入契约（TrainSpec / grid_spec / loader / hooks）
    "equity_selection.config.train_loader",
    "benchmark",                   # 基准指数中立层（唯一类 Index + 数据源组件 + 注册表）
    "benchmark.registry",          # 对照基准注册表唯一真身（BENCHMARK_POOLS / TIMING_BENCHES）
    "benchmark.custom.rules",      # 自建指数规则（口径真身 config/benchmark/custom/*.yaml）
    "benchmark.custom.members",    # 自建指数成分构建 + 模拟 ETF 持仓
    "benchmark.custom.build",      # 自建指数落盘 / 重跑入口（fetch.py build --benchmark）
    "benchmark.official.index_instances",  # 官方指数实例（配置驱动；不提供成分）
    "timings",                   # 中立择时框架（s1~s7 阶段目录 + strategies/ 策略层 + 包顶门面）
    "timings.asset",             # SingleAssetTiming 门面类（单资产 + 因子 → 七步）
    "timings.strategies",        # 策略层包（只声明清单与隔离纪律，无 re-export）
    "timings.strategies.multifactor",   # 因子合成档包装（composite）
    "timings.strategies.simple",         # 表达式择时档包装（expr）
    "equity_selection.index",                     # 薄编排包（配置解析 → 转调 SingleAssetTiming）
    "equity_selection.index.study",              # method: index 的配置视图 + 转调入口
    "timings.config.params",     # 择时阈值装载（阶段 → 步骤两级键集校验）
    "timings.factors",                   # 择时因子库（14 类别 × 67 因子，唯一注册面）
    "timings.s1_candidates.candidate_pool",        # 因子池展开
    "timings.s2_preprocess.matrix",      # 分位矩阵
    "timings.s3_single_filter.screening",    # 单因子筛查编排
    "timings.s4_group_filter.group_filtering",     # 组合筛查 + 七步漏斗
    "timings.s5_composite.weights",      # 权重三档
    "timings.s5_composite.signals",         # 合成信号 + 唯一 shift(1)
    "timings.s6_backtest.scan",        # 回测编排
    "timings.s7_report.report",          # HTML 报告
    "validation.backtest.cost",  # 税费口径真身（通用回测）
    "data.store.paths",        # 采集层配置真身（store 层最底层，不得依赖数据源）
    "data.contract.format_adapter",    # 源格式 → tushare 契约的唯一转换点
    "data.contract.board",      # 板块口径契约（数据层）
    "equity_candidates.pool_core",           # 点-in-time 建池纯计算核心
    "equity_candidates.resolve",        # 基础板块池 IO + 实验池解析（resolve_pool）
    "equity_candidates.boards",         # 基础板块池构建（build_boards，三市场同一实现）
    "equity_candidates.fetch.ingest",         # 池步骤 + 与 data.refresh 的拼接（唯一抓数入口）
    "data.freshness.verify",            # 数据体检（新鲜度与一致性；不 import 股票集合包）
    "equity_selection.multifactor.factors.runtime.mask",  # 点时池掩码唯一实现
    "equity_selection.multifactor.s2_preprocess.zscore",       # 截面标准化唯一实现
    "equity_selection.multifactor.s2_preprocess.preprocess_core",         # 去极值 / 中性化
    "equity_selection.multifactor.s5_composite.scoring",       # 加权合成打分唯一实现
    "validation.split",                  # 训练/测试切分唯一契约（纯日期计算）
    "rendering.html.page",         # 报告中立层：Report 装配器（两条报告线共用的唯一渲染入口）
    "rendering.html.charts",       # 报告中立层：声明式图表（内嵌 lightweight-charts）
    "timings.s5_composite.expr",     # 布尔信号表达式内核（levels 的唯一求值实现）
    "timings.s5_composite.levels",   # 多档位仓位表（首档命中 + 唯一收尾）
    "timings.s5_composite.rule_learn",  # 布尔规则学习器（训练窗内逐折调用）
    "data.sources.tushare.client",      # tushare 封装真身
    "data.sources.fetch_contract",                 # 取数入口统一契约（FetchResult / 规范参数族）
    "data.sources.dataset_registry",            # 数据集注册表（数据集 → 源/入口/参数/锚点 的唯一真身）
    # 注：`validation.tuning` 的库级入口与 `equity_selection.earnings_event.daily` 是**辅助入口**
    #     （train.py / predict.py 不依赖），不进本清单 —— 每个 MODULES 都是独立子进程 import，
    #     加这两项会让 L0 从 ~18s 涨到 ~35s；它们的可用性由「实跑一遍 --help / --preview」保证
    #     （见手册 §1.5.1 与 §9.4）。
]

ANCHOR_RE = re.compile(r"DOC-ANCHOR:\s*([^\s>]+)")


def _iter_py(root, base=None):
    """遍历 root 下的 .py，跳过 __pycache__，返回 (绝对路径, 相对 base 的路径)。

    `root` 也可以是**单个 .py**（评估域按文件登记锚点，如 `validation/summary.py`）。
    """
    base = base if base is not None else SRC
    out = []
    if os.path.isfile(root):
        return [(root, os.path.relpath(root, base).replace(os.sep, "/"))]
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__" and d not in _VENDORED_DIRS]
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                p = os.path.join(dirpath, fn)
                out.append((p, os.path.relpath(p, base).replace(os.sep, "/")))
    return sorted(out, key=lambda x: x[1])


def check_syntax(verbose):
    """1) 全量语法检查。"""
    errs = []
    total = 0
    for path, rel in _iter_py(SRC):
        total += 1
        try:
            with open(path, encoding="utf-8") as f:
                ast.parse(f.read())
        except SyntaxError as e:
            errs.append("%s: %s" % (rel, e))
    if verbose:
        print("[1] 语法检查：%d 个文件" % total)
    return errs


def check_imports(verbose):
    """2) 关键模块 import 体检（子进程隔离）。"""
    errs = []
    for mod in MODULES:
        code = "import sys; sys.path[:0] = %r; import %s" % ([SRC], mod)
        r = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            last = (r.stderr.strip().splitlines() or [""])[-1]
            errs.append("%s: %s" % (mod, last))
    if verbose:
        print("[2] import 检查：%d 个模块（解释器 %s）" % (len(MODULES), PY))
    return errs


def _doc_anchors(path):
    """读一篇文档里的 DOC-ANCHOR 集合（只认整行 HTML 注释，避免正文提到的示例被误采）。"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    out = set()
    for line in text.split("\n"):
        if line.strip().startswith("<!--"):
            m = ANCHOR_RE.search(line)
            if m:
                out.add(m.group(1))
    return out


def check_anchors(verbose):
    """3) 脚本「文档同步点」↔ 目标文档 DOC-ANCHOR 双向一一对应。

    2026-11-23 手册三分后：四篇锚点宿主（训练与配置 / 运维与运行 / 入口与模块总账 + 数据资产台账）。
    `SCAN_ROOTS` 每个代码域声明**允许的目标文档集合**（原手册按流程顺序组织，同一目录会同时命中多篇），
    脚本 docstring 声明其中之一；校验按**声明文档**分组双向比对：

    3a 脚本没写锚点 / 3b 锚点路径与自身路径不一致 / 3c 声明文档不在该域的允许集合内 /
    3d 文档里有锚点但无脚本 / 3e 脚本声明了但文档缺该段落。
    """
    errs = []
    doc_anchors = {doc: _doc_anchors(doc) for doc in ANCHOR_DOCS}

    script_anchors = {}      # rel -> (锚点路径, 允许集合, 正文)
    scanned = []
    for root, base, allowed in SCAN_ROOTS:
        for path, rel in _iter_py(root, base):
            # 跳过表按 basename 匹配（惯例）；含 `/` 的条目按相对路径匹配，
            # 用于 basename 会撞名的库模块（如 `s5_composite/run.py` vs `equity_selection/earnings_event/event_run.py`）。
            if (os.path.basename(path) in _ANCHOR_SKIP or rel in _ANCHOR_SKIP
                    or any(rel.startswith(d) for d in _ANCHOR_SKIP_DIRS)):
                continue
            scanned.append((path, rel, allowed))
            with open(path, encoding="utf-8") as f:
                body = f.read()
            m = ANCHOR_RE.search(body)
            if m:
                script_anchors[rel] = (m.group(1), allowed, body)

    # 3a 脚本没写锚点 → 改代码时无从定位文档段落
    for rel in sorted({rel for _, rel, _ in scanned} - set(script_anchors)):
        errs.append("脚本缺「文档同步点」锚点: %s" % rel)

    doc_re = re.compile(r"文档同步点:\s*(docs/[^\s@）)]+)")
    declared_docs = {}       # rel -> 归一化后的目标文档绝对路径
    for rel, (target, allowed, body) in sorted(script_anchors.items()):
        # 3b 脚本锚点路径与自身路径不一致 → grep 会跳错段落
        if target != rel:
            errs.append("锚点路径不一致: 脚本 %s 指向 %s" % (rel, target))
        # 3c 脚本声明的目标文档必须在该代码域的允许集合内
        m2 = doc_re.search(body)
        if not m2:
            errs.append("脚本缺目标文档声明: %s（docstring 顶部需写 `📌 文档同步点: docs/... @ DOC-ANCHOR:...`）" % rel)
            continue
        declared = os.path.normpath(os.path.join(_WS, m2.group(1)))
        allowed_norm = {os.path.normpath(d) for d in allowed}
        if declared not in allowed_norm:
            errs.append("锚点目标文档不符: 脚本 %s 写的是 %s，该代码域只允许 %s"
                        % (rel, m2.group(1), " / ".join(os.path.basename(d) for d in allowed)))
            continue
        declared_docs[rel] = declared

    # 3d / 3e 按**脚本声明的目标文档**分组双向比对
    for doc, anchors in doc_anchors.items():
        name = os.path.basename(doc)
        targets = {script_anchors[r][0] for r, d in declared_docs.items() if d == doc}
        for t in sorted(anchors - targets):
            errs.append("%s 锚点无对应脚本: %s" % (name, t))
        for t in sorted(targets - anchors):
            errs.append("%s 缺该脚本的段落: %s" % (name, t))

    if verbose:
        for doc, anchors in doc_anchors.items():
            n = sum(1 for _, d in declared_docs.items() if d == doc)
            print("[3] %s：脚本 %d 个 / 锚点 %d 个" % (os.path.basename(doc), n, len(anchors)))
    return errs


DOC_SUBDIRS = ("01_运维", "02_开发infra", "03_策略研究")
#: docs 根目录只允许这四个 `.md`（入口 + 公共两篇 + 篇目表；判据/红线/目录都不许在根再立一篇）
DOC_ROOT_ALLOW = {"README.md", "docs篇目.md", "公共_术语与口径.md", "公共_锚点协议.md"}
#: 导航层：唯一目录说明文件夹，只放目录类事实（内部文件名固定，缺篇/多篇即红）
DOC_NAV_DIR = "00_地图"
DOC_NAV_ALLOW = {"README.md", "仓库顶层.md", "src包与文件.md", "data目录.md"}
#: 导航层子目录：`src/` 逐包逐文件清单，一篇只讲一个包（与 `src/` 一级目录一一对应；
#: 例外：`equity_selection` 因三条策略线并列，拆成「总述 + 多因子线 + 财报事件线 + 指数线」四篇）
DOC_MAP_DIR = "src"
DOC_MAP_ALLOW = {
    "common.md", "structs.md", "benchmark.md", "data.md", "equity_candidates.md",
    "equity_selection.md", "equity_selection_multifactor.md",
    "equity_selection_earnings_event.md", "equity_selection_index.md",
    "timings.md", "validation.md", "inference.md", "rendering.md",
}
#: 第 32 项映射：`docs/00_地图/src/<篇>` → 该篇负责的包根（相对 `src/`）
DOC_MAP_PKG = {
    "common.md": "common",
    "structs.md": "structs",
    "benchmark.md": "benchmark",
    "data.md": "data",
    "equity_candidates.md": "equity_candidates",
    "equity_selection.md": "equity_selection",
    "equity_selection_multifactor.md": "equity_selection/multifactor",
    "equity_selection_earnings_event.md": "equity_selection/earnings_event",
    "equity_selection_index.md": "equity_selection/index",
    "timings.md": "timings",
    "validation.md": "validation",
    "inference.md": "inference",
    "rendering.md": "rendering",
}
#: `equity_selection.md` 只讲三条线的共用层（`guard.py` / `collect/` / `config/`），
#: 三条策略子包各有专篇：完备性判定必须排除，否则一篇要背四个包的清单。
DOC_MAP_EXCLUDE = {"equity_selection.md": ("multifactor", "earnings_event", "index")}


def check_doc_cross_links(verbose):
    """30) `docs/` 结构守卫：三册零跨册引用 + 根白名单 + 导航层目录白名单。

    1) `docs/{01_运维,02_开发infra,03_策略研究}/` 下的文档**不得互相引用**：
       禁止出现别的子目录名 + `.md`，也禁止跨册相对路径（`../01_运维/…`）。
       放行：同册互引、根篇（`README.md` / `docs篇目.md` / `公共_*.md`）、导航层 `00_地图/`、仓库路径。
    2) `docs/` 根目录只允许 `DOC_ROOT_ALLOW` 里的 `.md`（公共区不许再膨胀）。
    3) `docs/00_地图/` 必须存在，且内部 `.md` 必须与 `DOC_NAV_ALLOW` 完全一致。
    4) `docs/00_地图/src/` 内 `.md` 必须与 `DOC_MAP_ALLOW` 完全一致，且每个 `src/` 一级目录
       都有同名子篇（新增 `src/` 包必须同时建篇 + 加白名单）。
    """
    link_re = re.compile(r"(?:01_运维|02_开发infra|03_策略研究)/[^\s`（）()\[\]<>\"'，。；、]*\.md")
    up_re = re.compile(r"\.\./(01_运维|02_开发infra|03_策略研究)/")
    errs = []
    n_doc = 0
    for sub in DOC_SUBDIRS:
        d = os.path.join(_WS, "docs", sub)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".md"):
                continue
            n_doc += 1
            p = os.path.join(d, fn)
            with open(p, encoding="utf-8") as f:
                for i, line in enumerate(f, 1):
                    for m in link_re.finditer(line):
                        if not m.group(0).startswith(sub + "/"):
                            errs.append("%s/%s:%d 引用了别的册的文档: %s"
                                        % (sub, fn, i, m.group(0)))
                    for m in up_re.finditer(line):
                        if m.group(1) != sub:
                            errs.append("%s/%s:%d 跨册相对路径: %s"
                                        % (sub, fn, i, m.group(0)))

    # 2) docs 根白名单
    root = os.path.join(_WS, "docs")
    root_md = {fn for fn in os.listdir(root) if fn.endswith(".md")}
    for fn in sorted(root_md - DOC_ROOT_ALLOW):
        errs.append("docs/ 根目录多出非白名单文档: %s（根只允许 %s；新篇请按行为进三册，"
                    "目录说明进 %s/、篇目总表进 docs/docs篇目.md）"
                    % (fn, " / ".join(sorted(DOC_ROOT_ALLOW)), DOC_NAV_DIR))
    for fn in sorted(DOC_ROOT_ALLOW - root_md):
        errs.append("docs/ 根目录缺白名单文档: %s" % fn)

    # 3) 导航层目录白名单
    nav = os.path.join(root, DOC_NAV_DIR)
    if not os.path.isdir(nav):
        errs.append("导航层目录缺失: docs/%s/（仓库顶层 / src / data 的目录说明都在这里）" % DOC_NAV_DIR)
    else:
        nav_md = {fn for fn in os.listdir(nav) if fn.endswith(".md")}
        for fn in sorted(nav_md - DOC_NAV_ALLOW):
            errs.append("docs/%s/ 多出未登记文档: %s" % (DOC_NAV_DIR, fn))
        for fn in sorted(DOC_NAV_ALLOW - nav_md):
            errs.append("docs/%s/ 缺篇: %s" % (DOC_NAV_DIR, fn))

        # 4) 导航层 `src/` 子篇白名单 + 与 `src/` 一级目录一一对应
        map_dir = os.path.join(nav, DOC_MAP_DIR)
        if not os.path.isdir(map_dir):
            errs.append("导航层子目录缺失: docs/%s/%s/（逐包逐文件清单）" % (DOC_NAV_DIR, DOC_MAP_DIR))
        else:
            map_md = {fn for fn in os.listdir(map_dir) if fn.endswith(".md")}
            for fn in sorted(map_md - DOC_MAP_ALLOW):
                errs.append("docs/%s/%s/ 多出未登记文档: %s（新增 src 包须同步 DOC_MAP_ALLOW）"
                            % (DOC_NAV_DIR, DOC_MAP_DIR, fn))
            for fn in sorted(DOC_MAP_ALLOW - map_md):
                errs.append("docs/%s/%s/ 缺篇: %s" % (DOC_NAV_DIR, DOC_MAP_DIR, fn))
            src_root = os.path.join(_WS, "src")
            for pkg in sorted(os.listdir(src_root)):
                if pkg.startswith("__") or not os.path.isdir(os.path.join(src_root, pkg)):
                    continue
                if ("%s.md" % pkg) not in DOC_MAP_ALLOW:
                    errs.append("src/%s/ 缺逐包清单篇: 须建 docs/%s/%s/%s.md 并登记 DOC_MAP_ALLOW"
                                % (pkg, DOC_NAV_DIR, DOC_MAP_DIR, pkg))

    if verbose:
        print("[30] docs 三册 %d 篇零跨册引用；根 %d 篇在白名单；导航层 %d 篇 + src 子篇 %d 篇"
              % (n_doc, len(root_md), len(DOC_NAV_ALLOW), len(DOC_MAP_ALLOW)))
    return errs


#: 文档里出现的 `.md` 路径 token（可带 `./`、`../` 与目录；占位符 `<分区>` 由调用方跳过）
_DOC_MD_TOKEN = re.compile(
    r"(?:\.{1,2}/)?(?:[\w\u4e00-\u9fff\-]+/)*[\w\u4e00-\u9fff\-]+\.md")


def _doc_md_tokens(text):
    """抽取文本中的 `.md` token（去重，保持首次出现顺序）。"""
    seen, out = set(), []
    for tok in _DOC_MD_TOKEN.findall(text):
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _doc_ref_candidates(ref_path, tok, docs_by_name):
    """列出一个 `.md` token 的候选绝对路径（顺序即优先级；同名歧义不猜）。"""
    here = os.path.dirname(ref_path)
    cands = []
    if tok.startswith("docs/"):
        cands.append(os.path.join(_WS, tok))
    elif tok.startswith("./") or tok.startswith("../"):
        cands.append(os.path.normpath(os.path.join(here, tok)))
    elif "/" in tok:
        cands.append(os.path.normpath(os.path.join(here, tok)))
        cands.append(os.path.normpath(os.path.join(_WS, tok)))
    else:
        cands.append(os.path.normpath(os.path.join(here, tok)))
        cands.append(os.path.normpath(os.path.join(_WS, tok)))
        uniq = docs_by_name.get(tok) or []
        if len(uniq) == 1:
            cands.append(uniq[0])
    return cands


def _resolve_doc_ref(ref_path, tok, docs_by_name):
    """把 `.md` token 解析成仓库内真实文档（只认 `docs/**` 与根 `AGENTS.md`）；解析不到返回 None。"""
    if "<" in tok or ">" in tok:
        return None
    docs_prefix = os.path.join(_WS, "docs") + os.sep
    for cand in _doc_ref_candidates(ref_path, tok, docs_by_name):
        if cand == os.path.join(_WS, "AGENTS.md") or cand.startswith(docs_prefix):
            if os.path.isfile(cand):
                return cand
    return None


def check_docs_reachable(verbose):
    """31) docs 索引可达性：每篇 docs 文档必须从根 `AGENTS.md` 经引用到达；篇目表不得有死条目。

    入口链：根 `AGENTS.md` → `docs/README.md`（唯一入口）→ `docs/docs篇目.md`（篇目总表）
    或 `docs/README.md` §五 的具体条目 → 各篇。判据：
      1) `docs/**/*.md` 必须全部可达，否则报「孤儿文档」（新增篇没进索引，AI 永远看不到）；
      2) `docs/docs篇目.md` 里的 `.md` 引用必须落到真实文件，否则报「篇目表死条目」
         （引用已删 / 改名的篇）。
    `.md` token 解析优先级：`docs/` 前缀按仓库根；含目录的按引用者目录 → 仓库根；
    裸文件名按引用者目录 → 仓库根 → docs 内**唯一** basename（同名多篇——
    三册都有的 `硬约束与红线.md` 等——不猜，避免把不同篇误连成一片）。
    """
    docs_root = os.path.join(_WS, "docs")
    entry = os.path.join(_WS, "AGENTS.md")
    ledger = os.path.join(docs_root, "docs篇目.md")
    errs = []

    docs = []
    for dirpath, _dirnames, filenames in os.walk(docs_root):
        for fn in filenames:
            if fn.endswith(".md"):
                docs.append(os.path.normpath(os.path.join(dirpath, fn)))
    docs.sort()
    docs_by_name = {}
    for p in docs:
        docs_by_name.setdefault(os.path.basename(p), []).append(p)

    if not os.path.isfile(entry):
        return ["入口缺失: AGENTS.md（每篇 docs 都必须从它沿引用可达）"]

    cache = {}

    def tokens(path):
        if path not in cache:
            with open(path, encoding="utf-8") as f:
                cache[path] = _doc_md_tokens(f.read())
        return cache[path]

    reached = {entry}
    queue = [entry]
    while queue:
        cur = queue.pop()
        for tok in tokens(cur):
            nxt = _resolve_doc_ref(cur, tok, docs_by_name)
            if nxt and nxt not in reached:
                reached.add(nxt)
                queue.append(nxt)

    for p in docs:
        if p not in reached:
            errs.append("孤儿文档（从 AGENTS.md 沿引用走不到）: %s —— 在 docs/README.md §五 "
                        "或 docs/docs篇目.md 补一条引用" % os.path.relpath(p, _WS))

    if not os.path.isfile(ledger):
        errs.append("篇目表缺失: docs/docs篇目.md（docs 全篇目唯一索引）")
    else:
        for tok in tokens(ledger):
            if any(os.path.isfile(c) for c in _doc_ref_candidates(ledger, tok, docs_by_name)):
                continue
            if os.path.basename(tok) in docs_by_name:
                continue  # 同名多篇：篇目表只写篇名，歧义但不是死条目
            errs.append("篇目表死条目: `%s` 指向的文件不存在（见 docs/docs篇目.md）" % tok)

    if verbose:
        print("[31] docs %d 篇全部可从 AGENTS.md 到达；篇目表 %d 条引用无死条目"
              % (len(docs), len(tokens(ledger)) if os.path.isfile(ledger) else 0))
    return errs


def check_src_doc_map(verbose):
    """32) `src` 目录地图一致性：`docs/00_地图/src/*.md` 的文件树 ↔ 磁盘逐路径比对。

    只判结构事实（存在性 + 完备性），不做「行尾意图与 docstring 语义是否一致」的相似度判定——
    后者噪声极高（压缩转述天然低重合），交给规则人工保证（根 `AGENTS.md` §二「`src/` 结构变更纪律」）。

      1) **存在性**：文件树里的每个条目（`.py` / 目录 / 静态资源）必须真实存在；
      2) **完备性（文件）**：包内每个非 `__init__.py` 的 `.py` 都必须在文件树里出现；
      3) **完备性（目录）**：包内含 `.py` 的子目录（递归）必须作为目录条目出现；
      4) **块根解析**：取代码块前最近标题里的反引号路径（`### 1.1 \\`validation/backtest/\\``），
         候选依次为「仓库根 → 去掉首段 → 相对包根」，取第一个存在的目录；标题无可用路径时退回
         「包内 basename 唯一匹配」，仍解析不出直接报错（不许静默跳过，避免守卫假绿）。
    `__pycache__` 与不含 `.py` 的目录（`monitor/static/{css,vendor}`）不参与完备性，只参与存在性。
    """
    map_dir = os.path.join(_WS, "docs", DOC_NAV_DIR, DOC_MAP_DIR)
    errs = []

    def _walk_dirs(root):
        out = []
        for dirpath, dirnames, _f in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            out.append(dirpath)
        return out

    def _py_files(root):
        out = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in filenames:
                if fn.endswith(".py") and fn != "__init__.py":
                    out.append(os.path.relpath(os.path.join(dirpath, fn), root))
        return out

    def _dirs_with_py(root):
        """含 `.py`（递归）的子目录，相对包根；不含包根本身。"""
        out = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            rel = os.path.relpath(dirpath, root)
            if rel == ".":
                continue
            for _dp, _dn, _fn in os.walk(dirpath):
                if any(f.endswith(".py") for f in _fn):
                    out.append(rel)
                    break
        return out

    def _resolve_base(tok, pkg_abs):
        parts = [p for p in tok.strip().strip("/").split("/") if p]
        if not parts:
            return None
        cands = [os.path.join(SRC, *parts)]
        for i in range(1, len(parts)):
            cands.append(os.path.join(SRC, *parts[i:]))
        cands.append(os.path.join(pkg_abs, parts[-1]))
        for c in cands:
            if os.path.isdir(c):
                return os.path.normpath(c)
        return None

    for doc, pkg in DOC_MAP_PKG.items():
        doc_path = os.path.join(map_dir, doc)
        pkg_abs = os.path.join(SRC, pkg)
        if not os.path.isfile(doc_path):
            errs.append("缺篇: docs/00_地图/src/%s（第 30 项白名单要求存在）" % doc)
            continue
        if not os.path.isdir(pkg_abs):
            errs.append("%s: 包不存在 src/%s" % (doc, pkg))
            continue

        lines = open(doc_path, encoding="utf-8").read().splitlines()
        blocks, in_fence, cur, heading = [], False, None, ""
        for i, s in enumerate(lines, 1):
            if s.strip().startswith("```"):
                if in_fence:
                    blocks.append(cur)
                    in_fence = False
                else:
                    in_fence, cur = True, {"heading": heading, "line": i, "lines": []}
                continue
            if in_fence:
                cur["lines"].append((i, s))
            elif s.lstrip().startswith("#"):
                heading = s

        all_dirs = [os.path.normpath(d) for d in _walk_dirs(pkg_abs)]
        listed_files, listed_dirs = set(), set()
        for blk in blocks:
            body = [(i, s) for i, s in blk["lines"] if s.strip()]
            if not body:
                continue
            header = body[0][1].strip().rstrip("/")
            base = None
            for tok in re.findall(r"`([^`]+)`", blk["heading"]):
                base = _resolve_base(tok, pkg_abs)
                if base:
                    break
            if base is None:
                hits = [d for d in all_dirs if os.path.basename(d) == header]
                if len(hits) == 1:
                    base = hits[0]
            if base is None:
                errs.append("%s:%d 无法定位文件树根（标题里没有可用反引号路径，块首 `%s` 在包内也不唯一）"
                            % (doc, blk["line"], header))
                continue
            stack = []
            for _i, s in body[1:]:
                marks = [k for k in (s.find("├"), s.find("└")) if k >= 0]
                if not marks:
                    continue
                depth = min(marks) // 4
                rest = s[min(marks):].split("── ", 1)[-1]
                name = re.split(r"\s{2,}|#", rest.strip())[0].strip()
                if not name:
                    continue
                stack = stack[:depth]
                if name.endswith("/"):
                    listed_dirs.add(os.path.normpath(os.path.join(base, *stack, name.rstrip("/"))))
                    stack.append(name.rstrip("/"))
                else:
                    listed_files.add(os.path.normpath(os.path.join(base, *stack, name)))

        for p in sorted(listed_files):
            if not os.path.exists(p):
                errs.append("%s: 文件树列了磁盘没有 `%s`（已删/改名的条目要连同说明一起删）"
                            % (doc, os.path.relpath(p, _WS)))
        for p in sorted(listed_dirs):
            if not os.path.isdir(p):
                errs.append("%s: 文件树列了磁盘没有 `%s/`" % (doc, os.path.relpath(p, _WS)))

        exclude = DOC_MAP_EXCLUDE.get(doc, ())

        def _excluded(rel):
            return any(rel == e or rel.startswith(e + "/") for e in exclude)

        for rel in sorted(_py_files(pkg_abs)):
            if _excluded(rel):
                continue
            p = os.path.normpath(os.path.join(pkg_abs, rel))
            if p not in listed_files:
                errs.append("%s: 磁盘有 `.py` 但文件树没列 `%s`（补一行，行尾注释取该文件 docstring 首行）"
                            % (doc, os.path.relpath(p, _WS)))
        for rel in sorted(_dirs_with_py(pkg_abs)):
            if _excluded(rel):
                continue
            p = os.path.normpath(os.path.join(pkg_abs, rel))
            if p not in listed_dirs:
                errs.append("%s: 磁盘有子目录 `%s/`（含 .py）但文件树没列" % (doc, os.path.relpath(p, _WS)))

    if verbose:
        print("[32] src 目录地图一致性：%d 篇 / %d 处问题" % (len(DOC_MAP_PKG), len(errs)))
    return errs


def check_data_ledger(verbose):
    """4) 数据台账一致性（委托 scripts/check_data_doc.py，避免两处实现漂移）。"""
    import check_data_doc

    return check_data_doc.run_checks(verbose=verbose)


def check_experiment_overlap(verbose):
    """7) **已下线（2026-11-11）**：keep 重合检查。

    `scripts/check_experiment_overlap.py` 扫的是 `experiment/keep/**/*.py` 的重复函数定义 /
    互相 import / 跨实验引用；而 `experiment/` 自 2026-11-01 起已是**零脚本**红线（第 8 项守着），
    该目录下不存在 `.py`，检查恒真、只增加噪音。
    项号**保留不复用**：`docs/` 与 `CODEBUDDY.md` 有数十处「smoke 第 N 项」引用，重排会静默错位。
    """
    if verbose:
        print("[7] keep 重合检查：已下线（experiment/ 零脚本后无检查对象），保留项号不复用")
    return []


def check_experiment_no_scripts(verbose):
    """8) 零脚本目录：experiment/ 与 predict/ 下不允许任何 .py/.ipynb。

    · experiment/：命令结果由根入口 `train.py --config <train.yaml>` 产出；
    · predict/：线上策略只放 `predict.yaml` 与运行产物（README 已于 2026-11-13 删除，
      人读说明在 `docs/01_运维/运维与运行手册.md`「运行侧模块」小节），推理逻辑在 `predict.py` / `src/`；
    目录里出现脚本＝逻辑没有上提，规则被绕过。

    **豁免 `config_snapshot/`**（2026-11-19）：它是 `train.py` 开跑时把根 `config/` **整棵树**
    原样拷进来的留痕（`util/config_snapshot.py`），内容与根 `config/` 逐字相同——而根 `config/`
    自 2026-11-19 起本身就有 `.py`（`config/factor_library/*.py` 的 `FactorDecl`）。它不是实验逻辑，
    拷进来才发现「零脚本」被误判，因此整棵跳过；根 `config/` 自己的脚本由别处规则管。
    """
    roots = [os.path.join(_WS, "experiment"), os.path.join(_WS, "predict")]
    errs = []
    n = 0
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in {".git", "__pycache__", "config_snapshot"}]
            for name in sorted(filenames):
                if not name.endswith((".py", ".ipynb")):
                    continue
                n += 1
                rel = os.path.relpath(os.path.join(dirpath, name), _WS)
                where = "线上策略目录零脚本" if os.sep + "predict" + os.sep in os.sep + rel \
                    else "实验零脚本"
                errs.append("%s（%s：把逻辑上提 src/ 并暴露配置字段）" % (rel, where))
    if verbose:
        print("[8] 零脚本检查（experiment/ + predict/）：扫到 %d 个脚本（应为 0）" % n)
    return errs


def _ledger_block(text, name):
    """取 README 中 `<!-- KEEP-LEDGER:<name>:BEGIN -->` 与 `:END` 之间的内容；缺标记返回 None。"""
    begin, end = "<!-- KEEP-LEDGER:%s:BEGIN -->" % name, "<!-- KEEP-LEDGER:%s:END -->" % name
    if begin not in text or end not in text.split(begin, 1)[1]:
        return None
    return text.split(begin, 1)[1].split(end, 1)[0]


def _ledger_rows(block):
    """把 marker 区块内的 markdown 表格解析成 [cells] 列表（跳过表头与 `|---|` 分隔行）。"""
    rows = []
    for line in block.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and cells[0] and set(cells[0]) <= set("-: "):
            if rows:
                rows.pop()            # 紧邻分隔行的上一行 = 表头，不算数据行
            continue
        rows.append(cells)
    return rows


def _tokens(cell):
    """单元格内反引号包裹的 token（保序去重）。"""
    out = []
    for tok in re.findall(r"`([^`\n]+)`", cell):
        if tok not in out:
            out.append(tok)
    return out


#: ALIVE 表第一列写这个标记 = 该行是 `experiment/keep/` 根级非实验（如 `train_template`）
ROOT_LEDGER_MARK = "—"


#: 主题级失败台账文件名：`experiment/keep/<主题>/失败台账.md`
FAIL_LEDGER = "失败台账.md"

#: 主题目录下允许存在的**非实验**子目录：主题级汇总产物（如 `择时-港股-指数择时/doc/汇总_族内表现.html`）。
#: 它们不进 ALIVE 表（不是实验，没有 `train.yaml`），只跳过不校验；主题级只剩 `README.md` / 失败台账 / 实验目录 + 此白名单。
THEME_SKIP_DIRS = {"doc"}

#: 主题目录命名规范（2026-11-25 用户定；规则真身 `docs/02_开发infra/工程与目录约定.md` §3.2.1）：
#: `[选股|择时]-[市场]-[策略类型](-后缀)*`。市场**只能是一个**——并列写法（如 `港股A股`）不在集合内即判红。
THEME_TYPE_PREFIX = ("选股", "择时")
THEME_MARKETS = ("A股", "港股", "美股")
THEME_STRATEGIES = ("多因子策略", "财报策略", "指数择时")

#: 根级失败台账：`experiment/keep/失败台账.md`，装「无单一主题归属」的已删族（跨市场 / 跨策略线 / 工程清理）。
ROOT_FAIL_LEDGER = FAIL_LEDGER


def _bad_theme_name(name):
    """主题目录名是否违反 `[选股|择时]-[市场]-[策略类型](-后缀)*`；返回错误描述，合规返回 None。"""
    parts = name.split("-")
    hint = "%s-%s-%s(-后缀)" % ("|".join(THEME_TYPE_PREFIX), "|".join(THEME_MARKETS),
                                "|".join(THEME_STRATEGIES))
    if len(parts) < 3:
        return "缺段（应写成 %s）" % hint
    if any(not part for part in parts):
        return "存在空段（`--` 或首尾 `-`；应写成 %s）" % hint
    if parts[0] not in THEME_TYPE_PREFIX:
        return "第 1 段 `%s` 不是 %s 之一（应写成 %s）" % (parts[0], "/".join(THEME_TYPE_PREFIX), hint)
    if parts[1] not in THEME_MARKETS:
        return ("第 2 段 `%s` 不是单一市场 %s 之一（一个主题只能有一个市场，"
                "并列写法如 `港股A股` 要拆成两个主题）" % (parts[1], "/".join(THEME_MARKETS)))
    if parts[2] not in THEME_STRATEGIES:
        return "第 3 段 `%s` 不是 %s 之一（应写成 %s）" % (parts[2], "/".join(THEME_STRATEGIES), hint)
    return None


def check_experiment_ledger(verbose):
    """24) 实验目录台账一致性（2026-11-19 起三级）：`experiment/keep/<主题>/<实验>/` + 失败台账（根级 + 主题级）。

    契约（`experiment/keep/README.md` 与本节必须逐字一致）：
      · ① `<!-- KEEP-LEDGER:ALIVE:BEGIN -->` 表格**第 1 列 = 主题目录名**、**第 2 列 = 实验目录名**（都要反引号）；
        根级非实验（`train_template`）第 1 列写 `—`，第 2 列写目录名，只校验它仍在磁盘；
      · ② 第 1 列写主题、**第 2 列写 `—`** = 该主题当前无存活实验（主题目录只留 `README.md` + 失败台账）；
      · ③ `<!-- KEEP-LEDGER:DELETED-INDEX:BEGIN -->` 表格**第 2 列 = 台账文件路径**（反引号，相对 `keep/`）：
        第 1 列写 `—` 时 = 根级 `失败台账.md`，写主题时 = `<主题>/失败台账.md`；登记集合与磁盘**完全**一致
        （漏登记 / 多登记都判红）。主题台账**可选**（没有已删族的主题不必建）；
      · ④ 每份登记在案的台账必须自带 `<!-- KEEP-LEDGER:DELETED:BEGIN -->` 区块，表格**第 2 列 = 已删目录名**
        （可带 `主题/` 前缀）；
      · ⑤ 已删目录名的最后一段**不得出现在磁盘任何一层**；跨台账重名亦判红。
      · ⑥ 主题目录名必须是 `[选股|择时]-[单一市场]-[策略类型](-后缀)*`（`THEME_TYPE_PREFIX` / `THEME_MARKETS` /
        `THEME_STRATEGIES`）；一个主题只能有一个市场，并列写法（`港股A股`）要拆成两个主题。
    只认这两列、只认反引号 token：正文与附录会大量提到历史目录名与非目录 token
    （`holdings.json` / `inverse_vol` 等），全文扫必然误报。

    为什么要有这一项：`experiment/` 除 `keep/` 外不入库，目录一删就没有出处；台账若与磁盘漂移，
    「这个方向试过没有 / 为什么不通」的答案就会指向不存在的目录（2026-11-13 已发生过一次：
    台账写 `A股_低流动池_小市值单因子_宽度闸门_周频10只_7折` 已删，磁盘上还在）。
    """
    if not os.path.isfile(KEEP_LEDGER):
        return ["缺少实验目录台账: %s" % os.path.relpath(KEEP_LEDGER, _WS)]
    with open(KEEP_LEDGER, encoding="utf-8") as fh:
        text = fh.read()

    alive_block = _ledger_block(text, "ALIVE")
    index_block = _ledger_block(text, "DELETED-INDEX")
    missing = [n for n, b in (("ALIVE", alive_block), ("DELETED-INDEX", index_block)) if b is None]
    if missing:
        return ["台账缺标记区块 KEEP-LEDGER:%s（BEGIN/END 必须成对且与 smoke 逐字一致）" % n
                for n in missing]

    errs, pairs, root_items, empty_themes = [], [], [], set()
    for cells in _ledger_rows(alive_block):
        if len(cells) < 2:
            continue
        themes, exps = _tokens(cells[0]), _tokens(cells[1])
        if not themes:
            errs.append("台账 ALIVE 行缺主题（第 1 列）: %s" % cells[0][:40])
            continue
        for theme in themes:
            if theme == ROOT_LEDGER_MARK:
                for exp in exps:
                    root_items.append(exp)
                continue
            if not exps or exps == [ROOT_LEDGER_MARK]:   # 第 2 列写 `—` = 该主题当前无存活实验（只放 README + 失败台账）
                empty_themes.add(theme)
                continue
            for exp in exps:
                pairs.append((theme, exp))
    if not pairs:
        errs.append("台账 §三「存活实验总表」没解析出任何「主题/实验」对"
                    "（第 1 列写主题、第 2 列写实验目录，都要用反引号）")
    if len(set(pairs)) != len(pairs):
        errs.append("台账 §三「存活实验总表」有重复的「主题/实验」行")

    on_disk = {d for d in os.listdir(KEEP_DIR) if os.path.isdir(os.path.join(KEEP_DIR, d))}
    disk_themes = on_disk - set(root_items)
    for t in sorted(disk_themes):
        bad = _bad_theme_name(t)
        if bad:
            errs.append("主题目录名不符合命名规范: %s（%s）" % (t, bad))
    disk_pairs = set()
    for theme in disk_themes:
        for sub in os.listdir(os.path.join(KEEP_DIR, theme)):
            if sub in THEME_SKIP_DIRS:      # 主题级汇总产物（如 doc/），不是实验，不进 ALIVE 表
                continue
            if os.path.isdir(os.path.join(KEEP_DIR, theme, sub)):
                disk_pairs.add((theme, sub))

    declared_themes = {t for t, _ in pairs} | empty_themes
    for t in sorted(declared_themes - disk_themes):
        errs.append("台账 §三 记为「现有主题」但磁盘没有: %s" % t)
    for t in sorted(disk_themes - declared_themes):
        errs.append("磁盘存在主题目录但台账 §三 未登记: %s（新主题请补行并加主题 README）" % t)
    for t in sorted(empty_themes):
        alive = {e for th, e in disk_pairs if th == t}
        if alive:
            errs.append("台账 §三 把 %s 记为「空主题（第 2 列 —）」，但磁盘上有实验目录: %s"
                        % (t, ", ".join(sorted(alive))))
    for t, e in sorted(set(pairs) - disk_pairs):
        errs.append("台账 §三 记为「现有」但磁盘没有: %s/%s" % (t, e))
    for t, e in sorted(disk_pairs - set(pairs)):
        errs.append("磁盘存在但台账 §三 未登记: %s/%s（新建实验请补一行）" % (t, e))
    for e in sorted(set(root_items) - on_disk):
        errs.append("台账 §三 根级非实验记为「现有」但磁盘没有: %s" % e)

    # ---- 失败台账：README 路由 ⇄ 磁盘（根级 失败台账.md + `<主题>/失败台账.md`）
    declared = []
    for cells in _ledger_rows(index_block):
        if len(cells) < 2:
            continue
        themes, files = _tokens(cells[0]), _tokens(cells[1])
        if not themes or not files:
            errs.append("台账 DELETED-INDEX 行缺主题（第 1 列）或台账文件（第 2 列）: %s" % cells[0][:40])
            continue
        for f in files:
            if not f.endswith(FAIL_LEDGER):
                errs.append("台账 §四 第 2 列应写 `<主题>/%s` 或根级 `%s`: %s" % (FAIL_LEDGER, FAIL_LEDGER, f))
            elif themes == [ROOT_LEDGER_MARK] and f != ROOT_FAIL_LEDGER:
                errs.append("台账 §四 第 1 列写 `—`（根级台账）时第 2 列只能是 `%s`: %s" % (ROOT_FAIL_LEDGER, f))
            elif themes != [ROOT_LEDGER_MARK] and "/" not in f:
                errs.append("台账 §四 主题级台账应写 `<主题>/%s`（根级台账才在第 1 列写 `—`）: %s"
                            % (FAIL_LEDGER, f))
            declared.append(f)
    if not declared:
        errs.append("台账 §四「已删实验台账路由」没解析出任何失败台账文件"
                    "（第 2 列写 `<主题>/%s` 或根级 `%s`，要反引号）" % (FAIL_LEDGER, FAIL_LEDGER))
    elif len(set(declared)) != len(declared):
        errs.append("台账 §四「已删实验台账路由」有重复的失败台账文件行")

    disk_ledgers = sorted("%s/%s" % (t, FAIL_LEDGER) for t in disk_themes
                          if os.path.isfile(os.path.join(KEEP_DIR, t, FAIL_LEDGER)))
    if os.path.isfile(os.path.join(KEEP_DIR, ROOT_FAIL_LEDGER)):
        disk_ledgers = [ROOT_FAIL_LEDGER] + disk_ledgers
    for f in sorted(set(declared) - set(disk_ledgers)):
        errs.append("台账 §四 登记的失败台账在磁盘不存在: %s" % f)
    for f in sorted(set(disk_ledgers) - set(declared)):
        errs.append("磁盘存在失败台账但 §四 未登记: %s（新增主题请补一行）" % f)

    # ---- 各失败台账的 DELETED 区块：名字聚合 + 跨文件重名 + 不得存活
    deleted, owner = [], {}
    for rel in disk_ledgers:
        with open(os.path.join(KEEP_DIR, rel), encoding="utf-8") as fh:
            ftext = fh.read()
        block = _ledger_block(ftext, "DELETED")
        if block is None:
            errs.append("%s 缺标记区块 KEEP-LEDGER:DELETED（族表不能只写在正文里）" % rel)
            continue
        names = []
        for cells in _ledger_rows(block):
            if len(cells) > 1:
                names.extend(_tokens(cells[1]))
        if not names:
            errs.append("%s 的 DELETED 区块没解析出任何已删目录名（第 2 列要反引号）" % rel)
        for n in names:
            if n in owner and owner[n] != rel:
                errs.append("已删目录名在多个失败台账重复登记: %s（%s / %s）" % (n, owner[n], rel))
            owner.setdefault(n, rel)
        deleted.extend(names)

    existing_names = disk_themes | {e for _, e in disk_pairs} | set(root_items)
    for name in sorted(set(deleted)):
        if name.split("/")[-1] in existing_names:
            errs.append("失败台账记为「已删」但磁盘仍存在: %s（删目录或改回 §三）" % name)

    if verbose:
        print("[24] 实验目录台账：主题 %d 个 / 现有实验 %d 个 / 失败台账 %d 份 / 已删族成员 %d 个 / 磁盘实验 %d 个"
              % (len(declared_themes), len(set(pairs)), len(disk_ledgers), len(set(deleted)), len(disk_pairs)))
    return errs


def check_predict_scope(verbose):
    """25) 线上交付物候选域声明：`predict/*/predict.yaml` 必须显式写 `stock_candidates`。

    候选域是推理侧**唯一**的选股域（逐日 PIT 成员，条件取 t-1）。缺块/空块/写法不可解析时，
    推理要么报错、要么被各线的默认树补成「全市场」——两种都不该等到出信号那天才发现。

    本项是**纯离线静态校验**：读 YAML → 交付契约（外壳 + 方法级，含「必须显式声明候选域」）→
    `EquityCandidatesParser.parse` 解析候选域；不建池、不读行情。`method: index` 只校验 `start/end` 时间轴
    （该线不选股）。
    """
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from common.util import predict_file as pf
    from equity_candidates import EquityCandidates

    pred_dir = os.path.join(_WS, "predict")
    if not os.path.isdir(pred_dir):
        if verbose:
            print("[25] 线上交付物候选域：predict/ 不存在，跳过")
        return []

    errs, n = [], 0
    for name in sorted(os.listdir(pred_dir)):
        path = os.path.join(pred_dir, name, pf.PREDICT_FILE)
        if not os.path.isfile(path):
            continue
        n += 1
        rel = os.path.relpath(path, _WS)
        try:
            doc = pf.load_predict(path, deep=True)      # 外壳 + 方法级（含候选域声明）
        except SystemExit as e:
            errs.append("%s：%s" % (rel, str(e).splitlines()[0]))
            continue
        method = pf.method_of(doc)
        if method == "index":
            continue
        block = doc.get("stock_candidates") or {}
        if "collection" in block:
            # A 股引用形态（2026-11-13）：池字段在 `config/benchmark/custom/<名>.yaml`。
            # 名字存在性 / 是否排名型 / 多余键 已在 require_declared 里展开校验过；
            # 这里不建池（smoke 保持纯离线静态，不读宽表）。
            # 交付物**不得写 end**（恒 now）：写训练截止日会让线上过期后解析出空池
            # （2026-11-08 实测事故）。区间末端只在 train.yaml 写。
            if "end" in block:
                errs.append("%s：predict.yaml 的 stock_candidates 不得写 end（恒 now，"
                            "区间末端只在 train.yaml 写在 `stock_candidates.end`）" % rel)
            continue
        try:
            EquityCandidates().parser.parse(block, where=rel)
        except SystemExit as e:
            errs.append("%s：候选域不可解析（%s）" % (rel, str(e).splitlines()[0]))

    if verbose:
        print("[25] 线上交付物候选域：%d 份 predict.yaml，%d 处问题" % (n, len(errs)))
    return errs


# --------------------------------------------------------------------------- #
# 28) 研究可复现性：`research/keep/小市值低流动性因子研究/<NN>_*/` 的复现入口必须真实可达
# --------------------------------------------------------------------------- #
#: README 里被当作「复现入口」的引用类型（只要命中磁盘即算可达）
_REPRO_REF_PATTERNS = (
    # `experiment/<名>/train.yaml` —— 历史遗留形态，本项按错误处理（配置应该在本研究 arms/ 下）
    re.compile(r"experiment/([A-Za-z0-9_\u4e00-\u9fa5]+)/train\.yaml"),
    # `scripts/<名>.py` / `arms/<臂>/train.yaml` / `evidence/<名>.<ext>`（相对 README 所在目录）
    re.compile(r"(?<![A-Za-z0-9_/])((?:scripts|arms|evidence|doc)/[A-Za-z0-9_./\u4e00-\u9fa5-]+"
               r"\.(?:py|yaml|csv|json|html))"),
)

#: `/tmp/` 依赖：研究结论不许挂在临时目录（重启 / 换机即失）
_TMP_DEP_PATTERN = re.compile(r"(?<![A-Za-z0-9_])/tmp/[A-Za-z0-9_./-]+")


#: 主题级**非研究**目录：共享脚本（如 `scripts/repro_check.py`）与复现产物（`repro/`）。
#: 它们不属任何单个研究，不进「每研究必须自带代码」的校验。
THEME_LEVEL_DIRS = {"scripts", "repro"}


def _repro_units():
    """`research/keep/小市值低流动性因子研究/` 下的研究单元目录，排除主题级非研究目录。"""
    if not os.path.isdir(FACTOR_RESEARCH):
        return []
    return sorted(d for d in os.listdir(FACTOR_RESEARCH)
                  if os.path.isdir(os.path.join(FACTOR_RESEARCH, d))
                  and d not in THEME_LEVEL_DIRS)


def scan_research_reproducible(root=None):
    """扫 `小市值低流动性因子研究/` 各研究单元的 README，返回 `(errs, stats)`。

    判据（每条都对应一次真实事故）：
      1. **禁止只剩 README**：非白名单单元必须自带可跑代码——`scripts/`、`arms/` 或**顶层 `*.py`**
         三者之一（`research/keep/README.md` §四 明文允许研究目录顶层放脚本；
         2026-11-22 事故：`37`~`66` 共 30 个研究正本只剩 README，42 处复现命令指向不存在的文件）；
      2. **引用的脚本/配置/证据必须存在**（相对 README 所在目录解析）；
      3. **禁止 `experiment/<临时名>/train.yaml`**：`experiment/` 除 `keep/` 外不入库，
         这类引用从写下那天就是坏的（34 个臂名、42 处引用全是空的）；
      4. **禁止 `/tmp/` 依赖**；
      5. `arms/*/train.yaml` 的 `out:` 必须指回**本研究目录**（不许再写 `experiment/<临时名>`）；
      6. 转引单元（`REPRO_POINTER_DIRS`）必须写出「正本位置」。
    """
    base = root or FACTOR_RESEARCH
    errs, stats = [], {"units": 0, "refs": 0, "with_arms": 0}
    if not os.path.isdir(base):
        return errs, stats
    for unit in sorted(os.listdir(base)):
        unit_dir = os.path.join(base, unit)
        if not os.path.isdir(unit_dir) or unit in THEME_LEVEL_DIRS:
            continue
        stats["units"] += 1
        readme = os.path.join(unit_dir, "README.md")
        is_pointer = unit in REPRO_POINTER_DIRS
        is_unrecoverable = unit in REPRO_UNRECOVERABLE
        is_non_code = unit in REPRO_NON_CODE_DIRS
        has_scripts = os.path.isdir(os.path.join(unit_dir, "scripts"))
        has_arms = os.path.isdir(os.path.join(unit_dir, "arms"))
        has_top_py = any(name.endswith(".py")
                         and os.path.isfile(os.path.join(unit_dir, name))
                         for name in os.listdir(unit_dir))
        if has_arms:
            stats["with_arms"] += 1

        # 判据 1：非白名单必须有代码（scripts/、arms/ 或顶层 *.py）
        if not (has_scripts or has_arms or has_top_py
                or is_pointer or is_unrecoverable or is_non_code):
            errs.append("%s：只剩 README（须补代码：`scripts/`、`arms/` 或顶层 `*.py`；"
                        "若确属转引请加入 REPRO_POINTER_DIRS 并在 README 写「正本位置」；"
                        "无代码的外部素材请加入 REPRO_NON_CODE_DIRS）" % unit)

        if not os.path.isfile(readme):
            errs.append("%s：缺 README.md" % unit)
            continue
        with open(readme, encoding="utf-8") as fh:
            text = fh.read()

        # 判据 6：转引单元必须指明正本
        if is_pointer and "正本位置" not in text:
            errs.append("%s：转引单元必须在 README 写出「正本位置」" % unit)

        # 判据 3：禁 experiment/<临时名>/train.yaml
        for name in sorted(set(_REPRO_REF_PATTERNS[0].findall(text))):
            errs.append("%s/README.md：引用 `experiment/%s/train.yaml`——`experiment/` 除 keep/ 外"
                        "不入库，该路径必然不存在；配置应在 `%s/arms/` 下" % (unit, name, unit))

        # 判据 4：禁 /tmp/
        for path in sorted(set(_TMP_DEP_PATTERN.findall(text))):
            errs.append("%s/README.md：依赖临时路径 `%s`——重启/换机即失，须收进 evidence/ 或"
                        "改为脚本重建" % (unit, path))

        # 判据 2：引用的相对路径必须存在。
        # 解析顺序：先按**研究目录**（`scripts/` / `arms/` / `evidence/` / `doc/` 都是研究自带的），
        # 再按**工作区根**（`scripts/check_factor_library.py` 这类长期运维脚本是在根下的白名单脚本，
        # 研究 README 引用它是合法的，不能要求研究目录里再存一份）。
        for ref in sorted(set(_REPRO_REF_PATTERNS[1].findall(text))):
            stats["refs"] += 1
            if os.path.exists(os.path.join(unit_dir, ref)):
                continue
            if os.path.exists(os.path.join(_WS, ref)):
                continue
            errs.append("%s/README.md：引用 `%s` 不存在（既不在研究目录，也不在工作区根）"
                        % (unit, ref))

        # 判据 5：arms/*/train.yaml 的 out: 必须指回本研究
        # （`arms/README.md` 是臂清单说明，不是臂目录——只扫子目录）
        arms_dir = os.path.join(unit_dir, "arms")
        if os.path.isdir(arms_dir):
            arms = sorted(name for name in os.listdir(arms_dir)
                          if os.path.isdir(os.path.join(arms_dir, name)))
            for arm in arms:
                arm_yaml = os.path.join(arms_dir, arm, "train.yaml")
                if not os.path.isfile(arm_yaml):
                    errs.append("%s/arms/%s：缺 train.yaml" % (unit, arm))
                    continue
                with open(arm_yaml, encoding="utf-8") as fh:
                    head = fh.read(4096)
                match = re.search(r"^out:\s*(\S+)\s*$", head, re.M)
                if not match:
                    continue
                out_path = match.group(1)
                if not out_path.startswith("research/"):
                    errs.append("%s/arms/%s/train.yaml：`out: %s` 未指回研究目录"
                                "（应形如 research/keep/小市值低流动性因子研究/%s/arms/%s/result）"
                                % (unit, arm, out_path, unit, arm))
    return errs, stats


def check_research_reproducible(verbose):
    """28) 研究可复现性：每个研究单元自带可跑的代码与真实可达的复现入口。"""
    errs = _research_repro_self_test()
    found, stats = scan_research_reproducible()
    errs.extend(found)
    if stats["units"] == 0:
        if verbose:
            print("[28] 无因子研究目录，跳过")
        return errs
    if verbose:
        print("[28] 可复现性：%d 个研究单元 / %d 个本地引用 / %d 个带 arms/"
              % (stats["units"], stats["refs"], stats["with_arms"]))
    return errs


def check_auto_research_bounds(verbose):
    """29) 自动研究边界（2026-11-22）：回测框架禁改 + 因子库只增不删。

    委托 `scripts/check_auto_research_bounds.py`（规则唯一真身 = `docs/03_策略研究/自动研究要求.md` §1.3 / §1.9）：
      · A 段：`git diff <base>` 命中冻结区前缀（回测引擎 / s6 折内选参 / golden / 成本·引擎·阈值真身 /
        数据契约 / 自建基准与候选池口径）即判红——「尺子不能自己改」；
      · B 段：AST 对比基线与本轮 `config/factor_library/**` 的 `FACTS`，删 id 或改既有 id 的
        口径字段（`fn`/`params`/`freq`/`lookback_days`/`equity`/`timing`/`category`/`id`）即判红。

    基线 ref 缺省 `main`（可用 `QUANT_AUTO_BASE_REF` 覆盖）。基线取不到时**不判红**（打印提示），
    避免在非 git 环境或新克隆里让 smoke 因环境问题变红——真正的判定留给人跑该脚本时看输出。
    """
    script = os.path.join(_WS, "scripts", "check_auto_research_bounds.py")
    # 已知例外开闸：只在**走完** `docs/03_策略研究/自动研究要求.md` §1.3.2 四步流程
    # （用户书面同意 → 前视截断反算反证 → 等价性对拍禁 --regen → 台账留痕）后，
    # 由执行者临时设置 `QUANT_ALLOW_FROZEN="<理由 + 台账条目>"` 跑一次收口 smoke。
    allow = os.environ.get("QUANT_ALLOW_FROZEN", "").strip()
    cmd = [PY, script] + (["--allow-frozen", allow] if allow else [])
    try:
        r = subprocess.run(cmd, cwd=_WS, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return ["check_auto_research_bounds.py 超时（>180s）"]
    if verbose:
        print("[29] 自动研究边界：exit=%d" % r.returncode)
    if r.returncode == 2:
        if verbose:
            print("[29] 基线不可用，跳过（%s）" % ((r.stderr or "").strip().splitlines() or [""])[-1])
        return []
    if r.returncode != 0:
        out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        return ["check_auto_research_bounds.py 失败：" + (" | ".join(out[-6:]) if out else "无输出")]
    return []


def _research_repro_self_test():
    """第 28 项自检：造脏树断言能报出，造干净树断言 0 条（检测器自己不许坏掉）。"""
    import shutil
    import tempfile
    errs = []
    root = tempfile.mkdtemp(prefix="smoke_repro_")
    try:
        dirty = os.path.join(root, "小市值低流动性因子研究")
        # 脏树：只剩 README + 引用不存在的脚本 + 引用 experiment/临时名 + 依赖 /tmp
        os.makedirs(os.path.join(dirty, "01_坏研究"))
        with open(os.path.join(dirty, "01_坏研究", "README.md"), "w", encoding="utf-8") as fh:
            fh.write("# 坏研究\n\n```bash\n.venv/bin/python scripts/not_here.py\n"
                     ".venv/bin/python test/stages.py experiment/mf_dead/train.yaml s6\n"
                     ".venv/bin/python /tmp/some_script.py\n```\n")
        got, _ = scan_research_reproducible(dirty)
        if len(got) < 4:
            errs.append("检测器自检失败：脏树期望 ≥4 条违规（只剩README/脚本缺/experiment引用/tmp），"
                        "实得 %d 条（%s）" % (len(got), got))

        # 干净树：有 scripts/ + 引用真实存在的脚本 + arms 指向本研究
        clean = os.path.join(root, "干净")
        unit = os.path.join(clean, "02_好研究")
        os.makedirs(os.path.join(unit, "scripts"))
        os.makedirs(os.path.join(unit, "arms", "a1"))
        with open(os.path.join(unit, "scripts", "run.py"), "w", encoding="utf-8") as fh:
            fh.write("# stub\n")
        with open(os.path.join(unit, "arms", "a1", "train.yaml"), "w", encoding="utf-8") as fh:
            fh.write("name: a1\nout: research/keep/小市值低流动性因子研究/02_好研究/arms/a1/result\n")
        with open(os.path.join(unit, "README.md"), "w", encoding="utf-8") as fh:
            fh.write("# 好研究\n\n```bash\n.venv/bin/python scripts/run.py\n```\n")

        # 顶层 *.py 也算自带代码（`research/keep/README.md` §四 允许研究目录顶层放脚本）
        top = os.path.join(clean, "03_顶层脚本研究")
        os.makedirs(top)
        with open(os.path.join(top, "analyze.py"), "w", encoding="utf-8") as fh:
            fh.write("# stub\n")
        with open(os.path.join(top, "README.md"), "w", encoding="utf-8") as fh:
            fh.write("# 顶层脚本研究\n\n```bash\n.venv/bin/python analyze.py\n```\n")

        # 无代码外部素材：按名进 REPRO_NON_CODE_DIRS，不触发「只剩 README」
        material = os.path.join(clean, "小市值方案影响因素")
        os.makedirs(material)
        with open(os.path.join(material, "README.md"), "w", encoding="utf-8") as fh:
            fh.write("# 外部素材\n")

        got2, stats2 = scan_research_reproducible(clean)
        if got2:
            errs.append("检测器自检失败：干净树应为 0 条，实得 %d 条（%s）" % (len(got2), got2))
        if stats2["with_arms"] != 1:
            errs.append("检测器自检失败：干净树应识别 1 个带 arms 的单元，实得 %d"
                        % stats2["with_arms"])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return errs


def check_pool_index_configs(verbose):
    """26) 池/指数配置职责边界（2026-11-13 拆层）：

      · `config/equity_candidates/*.yaml` 只写池字段，**禁写** `end` / `weighting` / `etf`
        / `benchmark_pool` / `timing_order`（后四个是指数层概念）；
      · `config/benchmark/custom/*.yaml` 只写指数字段，**禁写**池字段
        （market / boards / exclude_* / filters / guard / topk / start）与 `end`。

    加载期 `pool_rules._pool_rule` / `rules._index_rule` 已经会报错，但那是「跑到才报」；
    本项让 `smoke` 在提交前就能看见越界写法——配置分层是这次重构的核心契约。
    """
    import yaml   # noqa: PLC0415

    errs = []
    pool_keys = {"key", "label", "market", "boards", "exclude_st", "exclude_new_days",
                 "filters", "guard", "topk", "start", "description"}
    index_keys = {"key", "label", "collection", "weighting", "description",
                  "benchmark_pool", "timing_order", "etf"}
    cfg_root = os.path.join(_WS, "config")
    for sub, allowed, hint in (
            ("equity_candidates", pool_keys,
             "池 yaml 只写选什么票（market/boards/filters/guard/topk/start…）"),
            (os.path.join("benchmark", "custom"), index_keys,
             "指数 yaml 只写 collection/weighting/etf…（池字段在 equity_candidates/）")):
        d = os.path.join(cfg_root, sub)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith((".yaml", ".yml")):
                continue
            rel = "%s/%s" % (sub.replace(os.sep, "/"), name)
            try:
                with open(os.path.join(d, name), encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception as e:                                  # noqa: BLE001
                errs.append("%s 解析失败：%s" % (rel, e))
                continue
            extra = sorted(set(data) - allowed)
            if extra:
                errs.append("%s 出现越界键 %s（%s）" % (rel, extra, hint))
    if verbose:
        print("[26] 池/指数配置边界：%d 处问题" % len(errs))
    return errs


def check_scripts_whitelist(verbose):
    """13) scripts/ 白名单：只允许长期运维 / 校验 / 定时任务。

    历史上 `scripts/` 从 4 个脚本膨胀到 35 个（21 个研究探针、1 个线上策略脚本、2 个一次性迁移），
    因为 `scripts/` 不参与锚点扫描 —— 往里扔脚本不会让体检变红。本项把「scripts/ 只放运维」
    变成机械校验，防止再次沉积：

      · 研究/探针/消融 → 能力上提 `src/`（划分与选参进 `validation/tuning/`、训练进 `s5_composite/fit.py`），
        参数扫描写 `train.yaml` 网格（见手册 §1.5.4），结论以该实验的 `doc/*.html` 为准（不写 README）；
      · 线上策略逻辑 → 上提 `src/`，交付物放 `predict/`；
      · 一次性迁移/回填 → 用完即删、不入库，命令写进对应文档备查。
    """
    errs = []
    if not os.path.isdir(SCRIPTS):
        return errs
    n = 0
    allowed = SCRIPTS_ALLOWED_PY | SCRIPTS_ALLOWED_SH | SCRIPTS_ALLOWED_OTHER
    for name in sorted(os.listdir(SCRIPTS)):
        p = os.path.join(SCRIPTS, name)
        if os.path.isdir(p):
            continue                      # __pycache__ 等
        if name.endswith((".py", ".sh", ".yaml", ".yml")):
            n += 1
            if name not in allowed:
                errs.append(
                    "%s（scripts/ 只放长期运维/校验：能力上提 src/，参数写 train.yaml 网格，"
                    "一次性脚本用完即删，结论以该实验的 doc/*.html 为准、不写 README）" % name)
    if verbose:
        print("[13] scripts/ 白名单：扫到 %d 个脚本/配置（允许 %d 个）" % (n, len(allowed)))
    return errs


def _test_nonpy_allowed(rel, top_dir, name):
    """test/ 下的非 .py 文件是否属于「测试资产」（否则视为运行产物）。"""
    if name in TEST_NONPY_NAMES_OK:
        return True
    if top_dir in TEST_NONPY_DIRS_OK:                 # golden/*.pkl（对拍快照）、fixtures/*.json
        return True
    if rel.replace(os.sep, "/") == "cli/samples/" + name and name in TEST_SAMPLES_ALLOW:
        return True
    return False


def check_test_dir(verbose):
    """23) test/ 目录合规：根级脚本白名单 + 子目录命名规则 + 禁止运行产物入库。

    三条子判据（`docs/02_开发infra/工程与目录约定.md` §1.1 的人工规则，这里做机械映射）：

      · 根级 `test/*.py` 只能命中 `TEST_ROOT_ALLOWED_PY`（总入口 + 5 个长期运行入口）。
        一次性报告/校验脚本不在这里 —— 它们要么跑完即删，要么上提 `scripts/`（同步其白名单）。
      · 子目录 `test/**/*.py` 文件名只能以 `test_` / `case_` / `_` 开头，或恰为 `conftest.py`
        （`run_all.py` 收 `test_*`、pytest 收 `case_*`，其余名字的脚本既不被收集也没人跑）。
      · `test/**` 只入库测试资产：`.py` / `README.md` / `.gitkeep` / `golden|fixtures` 下快照 /
        `cli/samples` 的三份样例 yaml。真跑样例写出的 config 快照、结果表、HTML 报告属运行产物，
        一律不入库（`.gitignore` 排除，本项兜底）。

    历史动机：2026-11-07 的批量提交把 4 个一次性脚本 + 一批样例运行产物卷进 `test/`，
    前者靠「文件名不以 `test_` 开头」躲过收集、后者没人看，都没在体检里暴露。
    """
    errs = []
    if not os.path.isdir(TEST_DIR):
        return errs
    n_py = n_other = 0
    for dirpath, dirnames, filenames in os.walk(TEST_DIR):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        rel_dir = os.path.relpath(dirpath, TEST_DIR)
        top_dir = "" if rel_dir == "." else rel_dir.split(os.sep)[0]
        for name in sorted(filenames):
            if name.endswith((".pyc", ".pyo")):
                continue                              # 缓存文件，`.gitignore` 已排除
            rel = name if rel_dir == "." else os.path.join(rel_dir, name)
            if name.endswith(".py"):
                n_py += 1
                if rel_dir == ".":
                    if name not in TEST_ROOT_ALLOWED_PY:
                        errs.append(
                            "test/%s（test/ 根级只允许 %s 六个入口；一次性报告/校验脚本不入库，"
                            "长期运维请上提 scripts/ 并同步 SCRIPTS_ALLOWED_PY，"
                            "见 docs/02_开发infra/工程与目录约定.md §1.1）"
                            % (rel, " / ".join(sorted(TEST_ROOT_ALLOWED_PY))))
                elif not (name.startswith(TEST_SUBDIR_PREFIX_OK) or name in TEST_SUBDIR_EXACT_OK):
                    errs.append(
                        "test/%s（test/ 子目录只允许 test_*.py（run_all 直跑自检）/ case_*.py"
                        "（pytest 用例）/ conftest.py / _*.py（冻结对拍与生成器））" % rel)
                continue
            n_other += 1
            if not _test_nonpy_allowed(rel, top_dir, name):
                errs.append(
                    "test/%s（test/ 只入库测试资产：.py / README.md / .gitkeep / golden|fixtures 快照 /"
                    " cli/samples 三份样例 yaml；运行产物不许入库，见 test/cli/samples/README.md）" % rel)
    if verbose:
        print("[23] test/ 目录合规：扫到 %d 个 .py（根级入口 %d 个）+ %d 个非 .py 文件"
              % (n_py, len(TEST_ROOT_ALLOWED_PY), n_other))
    return errs


def _src_top_names():
    """src/ 下可被 import 的顶层包名 + 模块名（研究脚本的白名单之一）。"""
    names = set()
    if not os.path.isdir(SRC):
        return names
    for name in os.listdir(SRC):
        p = os.path.join(SRC, name)
        if os.path.isdir(p):
            names.add(name)
        elif name.endswith(".py"):
            names.add(name[:-3])
    return names


def _stdlib_names():
    """标准库模块名（Python 3.10+ 有 sys.stdlib_module_names，低版本返回空集也不影响判定）。"""
    return set(getattr(sys, "stdlib_module_names", frozenset()))


def _iter_research_py(root):
    """research/ 下全部研究脚本（跳过 __pycache__ / .venv / .git）。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in {"__pycache__", ".git", ".venv"})
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                out.append(os.path.join(dirpath, fn))
    return out


def _research_unit_of(path, root):
    """研究脚本所属「研究单元」= `research/` 下的一级目录；`research/keep/<主题>/<研究>` 取三层。

    2026-11-19 起 `research/keep/` 是「主题 / 独立研究」两级结构：只取两层会把**同一主题下的
    两个研究**判成同一单元，跨研究 import 检测随之失效（本函数是该项检查的分组键）。
    """
    parts = os.path.relpath(path, root).split(os.sep)[:-1]
    if not parts:
        return ""
    if parts[0] == "keep":
        if len(parts) > 2:
            return os.sep.join(parts[:3])      # keep/<主题>/<研究>
        if len(parts) > 1:
            return os.sep.join(parts[:2])      # keep/<主题>（主题级脚本，如汇编脚本）
    return parts[0]


def scan_research_imports(root=None):
    """扫描 research/ 下 .py 的 import 边界，返回错误描述列表（空 = 合规）。

    规则（见 docs/02_开发infra/工程与目录约定.md 第三节）：
      · 只准 `import src/` 的顶层包 + 标准库 + 三方库；
      · 禁 `import experiment` / `import predict`（研究不得把实验配置或线上产物当输入）；
      · 禁跨研究目录互相 import（同目录内模块可互相引用；通用能力上提 src/）。
    """
    root = root or RESEARCH
    if not os.path.isdir(root):
        return []
    pys = _iter_research_py(root)
    if not pys:
        return []

    allowed = _stdlib_names() | _src_top_names()
    stem_units = {}          # 模块 stem -> 出现该 stem 的研究单元集合
    for p in pys:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem == "__init__":
            continue
        stem_units.setdefault(stem, set()).add(_research_unit_of(p, root))

    errs = []
    for p in pys:
        rel = os.path.join("research", os.path.relpath(p, root))
        try:
            with open(p, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=p)
        except SyntaxError as e:
            errs.append("%s:%s 语法错误（%s）" % (rel, e.lineno, e.msg))
            continue
        unit = _research_unit_of(p, root)
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:      # 相对 import 只在研究目录内部合法，不判
                    continue
                mods = [node.module] if node.module else []
            for mod in mods:
                top = mod.split(".")[0]
                if top in {"experiment", "predict"}:
                    errs.append(
                        "%s:%s import %s（研究脚本只准 import src/；"
                        "要复用实验参数请改为把能力上提 src/ 并暴露字段）"
                        % (rel, node.lineno, mod))
                    continue
                if top == "research":
                    errs.append(
                        "%s:%s import %s（禁止以包路径引用别的 research 目录；"
                        "同目录模块直接 import，通用能力上提 src/）"
                        % (rel, node.lineno, mod))
                    continue
                if top in allowed or unit in stem_units.get(top, ()):
                    continue
                if top in stem_units:
                    errs.append(
                        "%s:%s import %s（跨研究目录引用：该模块属于 %s；"
                        "请上提 src/ 或在本研究目录内复制最小实现）"
                        % (rel, node.lineno, mod, "、".join(sorted(stem_units[top]))))
    return errs


def _research_self_test():
    """检测器自检：合成树必须「脏树报警 3 条、干净树 0 条」，否则本身判坏。"""
    errs = []
    tmp = tempfile.mkdtemp(prefix="smoke_research_")
    try:
        a = os.path.join(tmp, "研究甲")
        b = os.path.join(tmp, "研究乙")
        os.makedirs(a)
        os.makedirs(b)

        def _write(path, text):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)

        _write(os.path.join(a, "bad.py"), "import experiment\nfrom predict import x\n")
        _write(os.path.join(b, "helper.py"), "VALUE = 1\n")
        _write(os.path.join(a, "cross.py"), "import helper\n")
        _write(os.path.join(a, "ok.py"), "import os\nimport sys\n")
        got = scan_research_imports(tmp)
        if len(got) != 3:
            errs.append("research 边界检测器自检失败：脏树期望 3 条违规，实得 %d 条（%s）"
                        % (len(got), " | ".join(got)))
        clean = os.path.join(tmp, "干净研究")
        os.makedirs(clean)
        _write(os.path.join(clean, "fine.py"), "import os\nimport pandas as pd\n")
        left = scan_research_imports(clean)
        if left:
            errs.append("research 边界检测器自检失败：干净树应为 0 条，实得 %d 条（%s）"
                        % (len(left), " | ".join(left)))

        # 2026-11-19：keep 改成「主题/研究」两级，同一主题下的两个研究必须是两个单元。
        # 若 `_research_unit_of` 只取两层，这里会漏报（单元被压成「主题」）→ 自检判坏。
        themed = os.path.join(tmp, "themed")
        t1 = os.path.join(themed, "keep", "主题甲", "研究甲")
        t2 = os.path.join(themed, "keep", "主题甲", "研究乙")
        os.makedirs(t1)
        os.makedirs(t2)
        _write(os.path.join(t2, "helper2.py"), "VALUE = 2\n")
        _write(os.path.join(t1, "cross2.py"), "import helper2\n")
        got2 = scan_research_imports(themed)
        if len(got2) != 1:
            errs.append("research 边界检测器自检失败：keep/主题/研究 树期望 1 条跨研究违规，实得 %d 条（%s）"
                        % (len(got2), " | ".join(got2)))
    finally:
        for dirpath, dirnames, filenames in os.walk(tmp, topdown=False):
            for fn in filenames:
                try:
                    os.remove(os.path.join(dirpath, fn))
                except OSError:
                    pass
            for dn in dirnames:
                try:
                    os.rmdir(os.path.join(dirpath, dn))
                except OSError:
                    pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass
    return errs


def check_research_boundaries(verbose):
    """14) research/ 依赖边界：禁 import experiment/predict、禁跨研究目录引用（含检测器自检）。"""
    errs = _research_self_test()
    if not os.path.isdir(RESEARCH):
        if verbose:
            print("[14] research/ 不存在，跳过（检测器自检 %s）" % ("通过" if not errs else "失败"))
        return errs
    pys = _iter_research_py(RESEARCH)
    errs.extend(scan_research_imports(RESEARCH))
    if verbose:
        print("[14] research 依赖边界：扫到 %d 个研究脚本，%d 处违规"
              % (len(pys), len(errs)))
    return errs


#: 策略包名（中立层 / 择时包都不得横向引用它们）
#: 三条权益选股策略线（2026-11-11 起是 `equity_selection` 的子包，绝对导入名各带一层前缀；
#: 这里沿用「叶子名」判定，`_root_of()` 会把 `equity_selection.multifactor` 归一到 `equity_selection`，
#: 再由 `_strategy_line_of()` 取出具体那一条线）
_STRATEGY_PACKAGES = ("equity_selection", "predict")

#: 策略线叶子名 → 用于「三条线互不 import」与中立层反向依赖判定
_STRATEGY_LINES = ("multifactor", "earnings_event", "index")

#: `equity_candidates` 里**函数内延迟 import** 的例外（模块级禁止）：
#: · `resolve.py → benchmark`：`_filters_tag` / `pool_label` / 最小成员守卫要识别默认基准池，
#:   而 `benchmark/custom/rules.py` 顶层 import `equity_candidates.resolve` 取池口径（2026-11-03 决议）；
#: · `codes.py → equity_selection`：「线上策略实际用到哪些票」这项事实只由策略侧定义
#:   （`predict/registry.codes()`），抓数名单必须按它取并集（2026-11-07 事故修复）。
#: 注：`collection: <名>` 的展开**不在本包**——唯一实现是编排层
#: `equity_selection/config/pool_ref.py::expand_pool_ref`（数据层不得正向依赖 benchmark）。
_EC_LAZY_ALLOW = {
    # 线上策略实际用到哪些票只由策略侧定义（`predict/registry.codes()`），抓数名单按它取并集
    ("fetch/codes.py", "equity_selection"),
}

#: 第 19 项的**存量例外**（`(相对 src 的路径, 被 import 的顶层包)`）：都是 2026-11-11 重排前就存在的
#: 函数内延迟 import，本次只搬目录、不改行为，故登记在案而不是让体检红着。要清就按「怎么清」列的动作做。
#:
#: 2026-11-13 已清零：两条都以「把实现上提到 common」的方式解决——
#:   · `common.util.io.zscore` → 唯一真身已搬到 `common/factor_operator/s2_preprocess/normalize.py`；
#:   · `common.factor_operator.folds` 的年折几何 → 已搬到 `s4_group_filter/folds.py`，
#:     `validation.wfo.windows.fold_years_in` 反向薄转发。
#: 策略层**公共配置**允许引用的策略线 spec：`TRAIN_BLOCK_SPECS` 是「块 → Spec 类」的注册表，
#: 必然引用各方法自己的 Spec（多因子 / 财报 / 指数）。在此登记是为让「公共层 → 策略线」的
#: 每一条依赖都可见（新增一条必须有对应登记理由），避免无声扩散。
_SEL_CONFIG_ALLOW = {
    ("config_contract.py", "equity_selection.multifactor"),
    ("config_contract.py", "equity_selection.earnings_event"),
    ("config_contract.py", "equity_selection.index"),
}

_LAYER_ALLOW = {
    # 池身份判定与 slug（`is_smallfreecapliq_pool` / `pool_label`）要读基准侧的池规则；
    # 拆包后 `equity_candidates.resolve` 里改为**函数内延迟 import**（模块级会成环），
    # 与拆包前 `equity_candidates/equity_candidates/resolve.py` 的同一例外等价（2026-11-13）。
    ("equity_candidates/resolve.py", "benchmark"),
    # 策略线的 `*_para` 子块是**纯配置声明**（只有 `Annotated` 字段，无执行逻辑）：
    # 公共配置契约要拼出 `strategy_equity_selection.para` 就必须引用它们，
    # 这条单向依赖不构成执行环（2026-11-15）。
    ("equity_selection/config/config_contract.py", "equity_selection"),
}


def _strategy_line_of(path):
    """`src/equity_selection/<line>/...` → `<line>`；其它路径返回 None。"""
    parts = os.path.relpath(path, SRC).replace(os.sep, "/").split("/")
    if len(parts) >= 2 and parts[0] == "equity_selection" and parts[1] in _STRATEGY_LINES:
        return parts[1]
    return None


def _import_roots(path):
    """解析一个 .py 的顶层 import 包名（`Import` / `ImportFrom`，含函数内延迟 import）。"""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _import_modules(path):
    """解析一个 .py 的**完整** import 模块串（`ImportFrom` 的相对 import 也解析成绝对名）。

    与 `_import_roots` 的分工：roots 只取顶层包名（够判「层与层」）；本函数判到具体子包，
    用于同层内部隔离（`timings.strategies.<A>` 不得引用 `<B>`）。
    """
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    rel = os.path.relpath(path, SRC).replace(os.sep, "/")
    pkg_parts = rel[:-3].split("/")[:-1]          # 所在包（`__init__.py` 与普通模块同一算法）
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:                        # 相对 import：按所在包上跳 level-1 层
                base = pkg_parts[:len(pkg_parts) - (node.level - 1)]
                out.add(".".join(base + ([node.module] if node.module else [])))
            elif node.module:
                out.add(node.module)
    return out


def check_layer_boundaries(verbose):
    """19) 分层边界（2026-11-11 目录重排后按新结构重写）。

    目标分层（自上而下单向）：

    ```
    入口 train.py / test_model.py / predict.py / scripts
      ├─→ equity_selection.{multifactor,earnings_event,index}   策略层（三条线互不 import）
      ├─→ inference / data / equity_candidates / validation
      └─ 以上都可 → benchmark（指数怎么造）/ timings（怎么择时）/ common（基础设施）
    ```

    * `src/common/`：**只**允许标准库 / 三方库 / `common.*`（配置、IO、GPU、并行、算子）；
    * `src/benchmark/`：允许 `data` / `equity_candidates` / `common`；不得 import 策略线 / `timings`
      / `inference` / `validation` / `rendering`（基准是各策略的被依赖方，不能反向要策略的东西）；
    * `src/timings/`：允许 `benchmark` / `data` / `validation` / `rendering.html` / `common`；
      **不得 import `equity_selection`**（尤其 `equity_selection.index`，否则成环）与 `inference`；
    * `src/equity_selection/`：三条线互不 import（`multifactor` / `earnings_event` / `benchmark` 两两零引用）；
    * `src/rendering/`：**什么业务包都不能 import**，只吃调用方拍平好的纯数据。
    """
    errs = []

    def _scan(pkg_dir, pkg_label, forbidden, hint):
        if not os.path.isdir(pkg_dir):
            return
        for path, rel in _iter_py(pkg_dir, pkg_dir):
            key = os.path.relpath(path, SRC).replace(os.sep, "/")
            for root in sorted(_import_roots(path)):
                if root not in forbidden or (key, root) in _LAYER_ALLOW:
                    continue
                errs.append("%s/%s 不得 import `%s`（%s）" % (pkg_label, rel, root, hint))

    # common/：基础设施，谁都不依赖（只准标准库/三方库/自身）
    _scan(COMMON, "common",
          _STRATEGY_PACKAGES + ("benchmark", "timings", "data", "validation", "inference",
                                "rendering", "equity_candidates", "equity_selection"),
          "基础层只依赖标准库与三方库")
    # monitor/（2026-11-23）：训练侧旁路监控，比 common 更底层 —— 只准标准库。
    # 人人可以 import 它（各策略线 / stages / s3），它不得 import 任何本地包（否则看板会绑架训练）。
    # 看板服务允许用基础层 `common`（发射器在 `common/util/monitor.py`，要读它的路径），
    # 但不得依赖任何业务包 / 策略线 —— 它只是「读事件」的展示层。
    _scan(MONITOR, "monitor",
          ("benchmark", "timings", "data", "validation", "inference", "rendering",
           "equity_candidates", "equity_selection", "structs")
          + _STRATEGY_PACKAGES,
          "看板服务只准依赖基础层：不得 import 业务包 / 策略线")
    # benchmark/：中立层，不得反向依赖策略 / 择时 / 编排 / 回测 / 渲染
    _scan(BENCHMARK, "benchmark",
          _STRATEGY_PACKAGES + ("timings", "inference", "validation", "rendering"),
          "基准层被各策略线共享，不能反向依赖")
    # timings/：不得依赖策略层（尤其 equity_selection.index，否则 timings → index → timings 成环）
    _scan(TIMING, "timings", _STRATEGY_PACKAGES + ("inference",),
          "择时层不得 import 策略线（应调 benchmark/common）")
    # 训练流程三段式的中立层件（2026-11-14）：样本 / 切分 / 策略契约只认「三段区间 + 日历」，
    # 数据、策略、择时全部由调用方注入 → 不得 import 策略线 / data / timings / inference / rendering。
    for pkg_dir, pkg_label in ((VAL_EVAL_UNIT, "validation/eval_unit"),
                               (VAL_SPLIT, "validation/split")):
        _scan(pkg_dir, pkg_label,
              _STRATEGY_PACKAGES + ("data", "timings", "inference", "rendering"),
              "训练三段式只认 Segment/日历，数据与策略由调用方注入")
    # structs/：最底层契约，只许用标准库（不 import 任何本地包）
    _scan(STRUCTS, "structs",
          ("common", "data", "equity_candidates", "equity_candidates", "benchmark",
           "validation", "structs", "rendering") + _STRATEGY_PACKAGES + ("timings", "inference"),
          "策略契约层只依赖标准库，反了就是分层破了")

    # 策略线两两互不 import（红线 3）
    es_dir = os.path.join(SRC, "equity_selection")
    if os.path.isdir(es_dir):
        for path, rel in _iter_py(es_dir, es_dir):
            line = _strategy_line_of(path)
            if line is None:
                continue
            for root in sorted(_import_roots(path)):
                if root != "equity_selection":
                    continue
                with open(path, encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=path)
                mods = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        mods.add(node.module)
                    elif isinstance(node, ast.Import):
                        mods.update(a.name for a in node.names)
                for m in sorted(mods):
                    parts = m.split(".")
                    if len(parts) >= 2 and parts[0] == "equity_selection" \
                            and parts[1] in _STRATEGY_LINES and parts[1] != line:
                        key = os.path.relpath(path, SRC).replace(os.sep, "/")
                        if (key, "equity_selection") in _LAYER_ALLOW:
                            continue
                        errs.append("equity_selection/%s 不得 import `%s`（三条策略线互不引用）"
                                    % (rel, m))

    # 策略层公共子包（2026-11-12）：`equity_selection/config`（输入契约）与
    # 输出契约已迁到 `validation/`（`experiment_folder` / `summary` / `metrics`），
    # 否则「公共层 → 策略线 → 公共层」成环、方法语义又会分叉成两套；
    # 2026-11-14：`equity_selection/collect`（数据集获取）同属公共下层——抓什么只由
    # `stock_candidates` 决定，**不得 import 任何策略线 / timings**。
    for pkg_dir, pkg_label, extra_forbidden in (
            (SEL_CONFIG, "equity_selection/config", ()),
            (SEL_COLLECT, "equity_selection/collect", ("timings",))):
        if not os.path.isdir(pkg_dir):
            continue
        for path, rel in _iter_py(pkg_dir, pkg_dir):
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            mods = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods.add(node.module)
                elif isinstance(node, ast.Import):
                    mods.update(a.name for a in node.names)
            for m in sorted(mods):
                parts = m.split(".")
                if len(parts) >= 2 and parts[0] == "equity_selection" \
                        and parts[1] in _STRATEGY_LINES:
                    if (rel, ".".join(parts[:2])) in _SEL_CONFIG_ALLOW:
                        continue
                    errs.append("%s/%s 不得 import `%s`（公共层不得反向依赖策略线）"
                                % (pkg_label, rel, m))
                if parts and parts[0] in extra_forbidden:
                    errs.append("%s/%s 不得 import `%s`（`io` 只依赖 common；timings 是中立层）"
                                % (pkg_label, rel, m))

    # 股票集合层（2026-11-15 合并后为**一个扁平包**）：只允许 data / common，不得 import
    # 任何策略包 / timings / benchmark / inference / validation（它们都是本包的调用方）；
    # `benchmark` 只允许 `resolve.py` 的**函数内延迟 import**（`benchmark/custom/*` 顶层 import
    # 本包取池口径，模块级互相 import 会成环，2026-11-03 既有约定）。
    ec_dir = os.path.join(SRC, "equity_candidates")
    if os.path.isdir(ec_dir):
        for path, rel in _iter_py(ec_dir, ec_dir):
            for root in sorted(_import_roots(path)):
                if (rel, root) in _EC_LAZY_ALLOW:
                    continue
                if ("equity_candidates/" + rel, root) in _LAYER_ALLOW:
                    continue
                if root in _STRATEGY_PACKAGES or root in ("timings", "benchmark", "inference",
                                                          "equity_selection", "validation"):
                    errs.append("equity_candidates/%s 不得 import `%s`（股票集合层与策略/基准/择时/推理无关；"
                                "benchmark 只允许 resolve.py 函数内延迟 import）" % (rel, root))

    # `data/` 与股票集合层的关系（2026-11-11 用户决议，按功能三层重构后细化）：
    #   · **允许**：`data/requirements.py` 函数内延迟 import `equity_candidates.parse`
    #     —— 解析（字段/板块/窗口/filters/topk）全仓只有一份，数据层不再自己读 stock_candidates；
    #   · **禁止**：import `equity_candidates` / `equity_candidates.fetch`
    #     （抓数名单与池构建由编排层以 codes= 传入；字符串形式的模块引用同样禁止）。
    data_dir = os.path.join(SRC, "data")
    if os.path.isdir(data_dir):
        for path, rel in _iter_py(data_dir, data_dir):
            for root in sorted(_import_roots(path)):
                if root == "equity_candidates":
                    with open(path, encoding="utf-8") as f:
                        tree = ast.parse(f.read(), filename=path)
                    mods = set()
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ImportFrom) and node.module:
                            mods.add(node.module)
                        elif isinstance(node, ast.Import):
                            mods.update(a.name for a in node.names)
                    ok = {m for m in mods if m.startswith("equity_candidates.parse")}
                    bad = {m for m in mods if m.startswith("equity_candidates")
                           and not m.startswith("equity_candidates.parse")}
                    if bad or not ok:
                        errs.append(
                            "data/%s 只允许函数内 import `equity_candidates.parse`（解析层），"
                            "不得 import %s（池/抓数由编排层传入）" % (rel, sorted(bad) or "其它子包"))
                    continue
            with open(path, encoding="utf-8") as f:
                src_text = f.read()
            if "equity_candidates." not in src_text:     # 便宜预筛
                continue
            for node in ast.walk(ast.parse(src_text, filename=path)):
                if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                        and node.value.startswith("equity_candidates.")):
                    errs.append("data/%s:%s 步骤字符串指向 `%s`（data 不得引用股票集合层）"
                                % (rel, getattr(node, "lineno", "?"), node.value))

    # 渲染中立层（2026-11-11）：只吃纯数据，不得 import 任何业务包（含编排层 inference）。
    if os.path.isdir(RENDERING):
        forbidden = (_STRATEGY_PACKAGES
                     + ("inference", "timings", "benchmark", "common",
                        "data", "validation", "equity_candidates"))
        for path, rel in _iter_py(RENDERING, RENDERING):
            for root in sorted(_import_roots(path)):
                if root in forbidden:
                    errs.append("rendering/%s 不得 import `%s`（渲染层只吃纯数据）" % (rel, root))

    # 反向依赖（2026-11-07 加）：`src/inference/` 是**编排层**（inference → 策略包，单向），
    # 策略包与其它层都不得 import 它。否则「谁来调策略」变成策略的依赖，
    # 单跑一条策略线就会连带拉起全部适配器，且实验/回测会被线上编排逻辑污染。
    for pkg in ("equity_selection", "timings", "benchmark", "common",
                "data", "validation", "equity_candidates"):
        pkg_dir = os.path.join(SRC, pkg)
        if not os.path.isdir(pkg_dir):
            continue
        for path, rel in _iter_py(pkg_dir, pkg_dir):
            with open(path, encoding="utf-8") as f:
                if "inference" not in f.read():      # 便宜预筛，命中注释不算违规（下面按 AST 判）
                    continue
            if "inference" in _import_roots(path):
                errs.append("%s/%s 不得 import `inference`（编排层只能单向调策略包）" % (pkg, rel))

    # 择时策略层隔离（2026-11-19）：六档策略各占一个目录，**策略之间零 import**；
    # 共享层（`timings/` 下除 `strategies/` 外）**不得 import 任何策略包**（含函数内延迟 import）。
    # 共享层要定位策略只能读 `timings/registry.py` 的字符串表（AST 看不到字符串，天然合规）。
    strat_root = os.path.join(TIMING, "strategies")
    if os.path.isdir(strat_root):
        for path, rel in _iter_py(strat_root, strat_root):
            self_pkg = rel.split("/")[0]
            for mod in sorted(_import_modules(path)):
                if not mod.startswith("timings.strategies."):
                    continue
                other = mod[len("timings.strategies."):].split(".")[0]
                if other != self_pkg:
                    errs.append("timings/strategies/%s 不得 import `%s`（策略之间互不引用）"
                                % (rel, mod))
    for path, rel in _iter_py(TIMING, TIMING):
        if rel.startswith("strategies/"):
            continue
        for mod in sorted(_import_modules(path)):
            if mod == "timings.strategies" or mod.startswith("timings.strategies."):
                errs.append("timings/%s 不得 import `%s`（共享层不得反向依赖策略层："
                            "定位策略只读 `timings/registry.py` 的字符串表）" % (rel, mod))

    if verbose:
        print("[19] 层边界：common / benchmark / timings 单向依赖 + 三条策略线互不 import"
              " + 反向依赖 inference + rendering 只吃纯数据 + 择时策略间隔离：%d 处违规" % len(errs))
    return errs


def check_train_template(verbose):
    """10) train.yaml 模板同步：`experiment/keep/train_template/equity_selection/` ⟷ 代码字段（纯静态，秒级）。

    模板是 `train.yaml` 的「字段字典」，与具体实验取值无关。代码里新增/删除一个
    `*_cfg.get("...")` 字段却没同步模板，模板就会变成过期文档；本项把它变成红灯。
    """
    script = os.path.join(_WS, "scripts", "check_train_template.py")
    try:
        r = subprocess.run([PY, script],
                           cwd=_WS, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return ["check_train_template.py 超时（>120s）"]
    if verbose:
        print("[10] train.yaml 模板同步：exit=%d" % r.returncode)
    if r.returncode != 0:
        out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        return ["check_train_template.py 失败：" + (" | ".join(out[-4:]) if out else "无输出")]
    return []


def check_factor_library(verbose):
    """统一因子库（2026-11-19）：键集 / 双向覆盖 / 能力判定 / 双形态数值一致 / 下线清单。

    委托 `scripts/check_factor_library.py`（同一份实现，避免两处漂移）：
    它装载 `config/factor_library/**`，核对选股声明与择时注册表双向覆盖，
    并对每个双形态因子验「面板取单列 ≡ 单列单独算」（atol=1e-6）。
    """
    script = os.path.join(_WS, "scripts", "check_factor_library.py")
    try:
        r = subprocess.run([PY, script], cwd=_WS, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return ["check_factor_library.py 超时（>180s）"]
    if verbose:
        print("[factor-library] exit=%d" % r.returncode)
    if r.returncode != 0:
        out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        return ["check_factor_library.py 失败：" + (" | ".join(out[-4:]) if out else "无输出")]
    return []


def check_pool_freshness(verbose):
    """11) 股票池时效校验（委托 scripts/check_pool_freshness.py，只读离线）。"""
    script = os.path.join(_WS, "scripts", "check_pool_freshness.py")
    try:
        r = subprocess.run([PY, script], cwd=_WS,
                           capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return ["check_pool_freshness.py 超时（>180s）"]
    if verbose:
        print("[11] 股票池时效：exit=%d" % r.returncode)
    if r.returncode != 0:
        out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        return ["check_pool_freshness.py 失败：" + (" | ".join(out[-4:]) if out else "无输出")]
    return []


def check_wide_store(verbose):
    """12) 宽表分片体检（委托 `scripts/check_wide_store.py --fast`，秒级、不联网）。

    2026-11-09：旧单文件缓存退役；本项改为跑分片体检的
    快速模式（跳过内容哈希重算与按票比对），保住「宽表结构/元数据一致」这道哨兵。
    """
    script = os.path.join(_WS, "scripts", "check_wide_store.py")
    if not os.path.exists(script):
        return ["check_wide_store.py 不存在"]
    try:
        r = subprocess.run([sys.executable, script, "--fast"],
                           cwd=_WS, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return ["check_wide_store.py --fast 超时（>180s）"]
    if r.returncode == 0:
        print("✓ 宽表分片体检 通过", flush=True)
        return []
    out = [x for x in (r.stdout or "").splitlines() if x.strip()]
    return ["check_wide_store.py 体检失败：" + (" | ".join(out[-4:]) if out else "无输出")]
def check_factor_panel_tail(verbose):
    """20) 因子面板尾部健康（委托 `check_factor_panels.py --panels-only --strict`）。

    守卫的是「面板日期轴覆盖 ≠ 数据可用」这条最贵的坑：因子面板构建早于当天行情/估值
    落盘时，尾部若干交易日会被写成**整行 NaN**；此后面板「已覆盖到最新日」的判定让它
    永久冻结。实测 `f_bp` 冻结 4 个交易日（20261026~20261029），在 smallFreeCapLiq 池月末采样
    口径下把 2026 年缺失率从 0.4% 放大到 10.57%，被误判成「数据源太差」。

    只读 + 列裁剪（每面板读 32 个哨兵列），260 个面板约 10 秒。
    """
    script = os.path.join(_WS, "scripts", "check_factor_panels.py")
    try:
        r = subprocess.run([PY, script, "--panels-only", "--strict"], cwd=_WS,
                           capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return ["check_factor_panels.py --panels-only 超时（>180s）"]
    if verbose:
        print("[20] 因子面板尾部健康：exit=%d" % r.returncode)
    if r.returncode != 0:
        out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        picked = [ln.strip() for ln in out if "尾部整行为空" in ln]
        return ["因子面板尾部存在整行空（跑 `python scripts/check_factor_panels.py --repair` 修复）："
                + (" | ".join(picked[:6]) if picked else " | ".join(out[-4:]))]
    return []


def check_equivalence_self_test(verbose):
    """9) 等价校验自测：**内联**验 `src/common/util/io/panel_diff.py`（纯离线、毫秒级）。

    守卫的是「比对工具自身」：它曾两度因并集是 list 却按 dict 处理、报告缺键，在跑完分钟级
    重算后才崩。原实现是子进程跑 `scripts/check_pool_equivalence.py --self-test`；
    该脚本 2026-11-11 下线后，这里用合成数据直接断言三条不变量（项号保留）：
      ① 面板比对 NaN 与 NaN 等价、改一个值必须判差异；
      ② 成员比对（`{日期: [代码]}`）同集为一致、缺一只必判差异；
      ③ 标量比对只比「旧产物已有」的键（历史产物缺键不算差异）。
    """
    import numpy as np
    import pandas as pd

    if SRC not in sys.path:                             # 本脚本默认只把 scripts/ 放进 path
        sys.path.insert(0, SRC)
    from common.util.io import panel_diff as pdiff

    errs = []

    def _panel(df):
        return pdiff.compare_panel(df, df)

    try:
        base = pd.DataFrame(
            {"600000.SH": [1.0, np.nan, 3.0], "000001.SZ": [np.nan, 2.0, 3.0]},
            index=["20260105", "20260106", "20260107"]).astype("float32")
        if not _panel(base).same:
            errs.append("panel_diff：同一面板自比应为一致（NaN 必须与 NaN 等价）")
        bumped = base.copy()
        bumped.iloc[0, 0] = 9.0
        if pdiff.compare_panel(base, bumped).same:
            errs.append("panel_diff：改一个值后仍判一致（差异检测失效）")

        members = {"20260105": ["600000.SH", "000001.SZ"]}
        if not pdiff.compare_members(members, dict(members)).same:
            errs.append("panel_diff：同一成员表自比应为一致")
        fewer = {"20260105": ["600000.SH"]}
        if pdiff.compare_members(members, fewer).same:
            errs.append("panel_diff：缺一只成员仍判一致（成员差异检测失效）")
        if not pdiff.compare_set(["a", "b"], ["b", "a"]).same:
            errs.append("panel_diff：list 入参（并集形态）应可比较且顺序无关")

        if pdiff.compare_scalars({"a": 1}, {"a": 1, "b": 2}, ["a", "b"]).same is not True:
            errs.append("panel_diff：旧产物缺键不应算差异")
    except Exception as e:                              # noqa: BLE001  自测自身崩了也要报
        errs.append("panel_diff 自测异常：%s: %s" % (type(e).__name__, e))

    if verbose:
        print("[9] 等价自测（panel_diff 内联）：%s" % ("通过" if not errs else "失败"))
    return errs


# 第 5 项要扫的关键产物：路径（相对工作区根）→ 判定函数返回 (是否空, 描述)
# 只登记当前真实存在的实验产物；不存在的路径会跳过（历史实验目录已下线，不再登记）
# 2026-11-13：原登记 `experiment/keep/weekly5_小市值低流动性/...` 已随该目录在筛选轮删除而下线，
# 改成登记现存入库的 WFO 实验（s3 粗筛 + s7 网格各一条，前者判 n_days、后者判 oos 段非空）。
RESULTS_EMPTY = [
    ("experiment/keep/weekly5_smallcap_融合择时_WFO/result/s3_single_filter/"
     "3_1_screen_ic_screened_daily.csv", "csv_screened"),
    ("experiment/keep/weekly5_smallcap_融合择时_WFO/result/s7_backtest/7_1_scan_grid.json",
     "json_scan_grid"),
]


def _probe_json_ic(fp):
    import json
    with open(fp, encoding="utf-8") as f:
        d = json.load(f)
    fs = d.get("factors") or []
    if not fs:
        return True, "factors 为空"
    ns = [x.get("n", 0) for x in fs]
    if all(n == 0 for n in ns):
        return True, "全部因子 n=0（IC 没算出来，通常因面板与池代码格式对不上）"
    return False, "n=%s" % ns


def _probe_csv_screened(fp):
    import csv
    if SRC not in sys.path:                 # 表头中英对照的真身在 src/，单独 import 不起 pandas 之外的副作用
        sys.path.insert(0, SRC)
    from equity_selection.multifactor.config import field_labels as fl
    with open(fp, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return True, "无数据行"
    # 2026-11-03 起表头落盘即中文（`n_days` → 天数），两种表头都要认；
    # 2026-11-13：`s3_single_filter/3_1_screen_ic_screened_*.csv` 落的是「样本数」而不是 n_days，
    # 因此按「n_days → 样本数」顺序取第一个存在的列（两者都用于判「这张表是不是空的」）。
    cols = set(rows[0])
    col = next((c for c in (fl.zh("n_days"), "样本数", "n_days") if c in cols), None)
    if col is None:
        return True, "找不到 n_days / 样本数 列，无法判定空产出（表头：%s）" % "、".join(sorted(cols))
    ns = [int(float(r.get(col) or 0)) for r in rows]
    if all(n == 0 for n in ns):
        return True, "全部 %d 行 %s=0（因子面板与 ret_panel/池 无交集）" % (len(rows), col)
    return False, "%d 行，%s>0 的有 %d 个" % (len(rows), col, sum(1 for n in ns if n > 0))


def _probe_json_metrics(fp):
    import json
    with open(fp, encoding="utf-8") as f:
        d = json.load(f)
    if int(d.get("n_weeks", 0) or 0) == 0 or int(d.get("n_trades", 0) or 0) == 0:
        return True, "n_weeks=%s n_trades=%s（回测没跑出交易）" % (d.get("n_weeks"), d.get("n_trades"))
    return False, "n_weeks=%s n_trades=%s" % (d.get("n_weeks"), d.get("n_trades"))


def _probe_json_scan_grid(fp):
    """`7_1_scan_grid.json`：`oos` 段（固定口径 8 折拼接）必须非空且每档 n_days > 0。"""
    import json
    with open(fp, encoding="utf-8") as f:
        d = json.load(f)
    oos = d.get("oos") or {}
    if not oos:
        return True, "oos 段为空（网格没跑出任何组合）"
    days = [int((v or {}).get("n_days", 0) or 0) for v in oos.values()]
    if all(n == 0 for n in days):
        return True, "oos 全部 %d 档 n_days=0（回测没走通交易日）" % len(days)
    return False, "%d 档，最大 n_days=%d" % (len(days), max(days))


_PROBES = {"json_ic": _probe_json_ic, "csv_screened": _probe_csv_screened,
           "json_metrics": _probe_json_metrics, "json_scan_grid": _probe_json_scan_grid}


def check_empty_outputs(verbose):
    """5) 关键产物空值断言：experiment/ 下已存在的关键产物若为「全 0 / 全空」即判失败。

    文件不存在则跳过（回测/IC/粗筛产物可再生成，不强制存在）。
    """
    results = _WS
    errs = []
    checked = 0
    for rel, kind in RESULTS_EMPTY:
        fp = os.path.join(results, rel)
        if not os.path.exists(fp):
            if verbose:
                print("    [5] 跳过（不存在）%s" % rel)
            continue
        checked += 1
        try:
            empty, desc = _PROBES[kind](fp)
        except Exception as e:
            errs.append("%s 解析失败：%s" % (rel, e))
            continue
        if empty:
            errs.append("%s 空产出：%s" % (rel, desc))
        elif verbose:
            print("    [5] %s OK（%s）" % (rel, desc))
    if verbose or not errs:
        print("[5] 关键产物空值断言：检查 %d 个文件" % checked)
    return errs


def check_factor_catalog(verbose):
    """15) 因子目录一致性：属性表 ↔ 各库注册表双向覆盖 + 预热 AST 守卫（秒级、纯离线）。

    守卫的是「一个因子只有一处属性真身」这条纪律：
      · `factors/declarations/` 的全部声明（当前 235 条，2026-11-04 去 flow、2026-11-05 去 macro）↔ `factors/formulas/` 的公式（双向覆盖）；
      · 词表合法（子类 / 方向 / 频率 / 依赖 / 加热类型）；
      · 预热窗口 `spec.lookback` >= AST 从公式源码推导的值（不足会静默生产失真因子值）；
      · 具名候选集合（真身 `config/equity_selection/multifactor/factor_sets.yaml`，经 `presets.FACTOR_SETS`
        装载）规则：只允许 base id（无 `@w`/`@m`）/ 每子类 <= 上限 / 覆盖度不漂移。
    注意：这里**真的 import 各库模块**（要 bind 公式），因此放在子进程里跑，避免污染 smoke 进程。
    """
    src = os.path.join(_WS, "src")
    errs = []
    for code, label in (
        ("from equity_selection.multifactor.factor_library import LIBRARY;"
         "p=LIBRARY.validate_all();"
         "assert not p, p; print('ok', len(LIBRARY.ids()))", "因子目录双向校验"),
        ("from equity_selection.multifactor.factor_library import LIBRARY;"
         "p=LIBRARY.validate_lookback();"
         "assert not p, p; print('ok')", "预热窗口 AST 守卫"),
        ("from equity_selection.multifactor.config import presets;"
         "p=presets.validate_sets();"
         "assert not p, p;"
         "print('ok', {k: len(v) for k, v in presets.FACTOR_SETS.items()})", "候选集合自检"),
    ):
        args = ["-c", code]
        try:
            r = subprocess.run([PY] + args, cwd=src, capture_output=True,
                               text=True, timeout=180)
        except subprocess.TimeoutExpired:
            errs.append("%s超时（>180s）" % label)
            continue
        if r.returncode != 0:
            out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
            errs.append("%s失败：%s" % (label, " | ".join(out[-6:]) if out else "无输出"))
    if verbose:
        print("[15] 因子目录一致性：%d 处问题" % len(errs))
    return errs


def check_no_cli_in_src(verbose):
    """16) src/ 禁 CLI：argparse / sys.argv / `if __name__ == "__main__"` 一律判红。

    白名单为空（连 `--self-test` 也不行）：自检属测试，放 `test/`；运维属脚本，放 `scripts/`。
    用 AST 而非正则：注释与文档字符串里提到 argparse 不算违规，只有真的 exec 形态才算。
    """
    errs = []
    for dirpath, dirnames, filenames in os.walk(SRC):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, _WS)
            try:
                src = open(p, encoding="utf-8").read()
                tree = ast.parse(src)
            except (OSError, SyntaxError):
                continue                                    # 语法问题归第 1 项
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    if any(a.name == "argparse" for a in node.names):
                        errs.append("%s:%d 出现 `import argparse`" % (rel, node.lineno))
                elif isinstance(node, ast.ImportFrom) and node.module == "argparse":
                    errs.append("%s:%d 出现 `from argparse import`" % (rel, node.lineno))
                elif isinstance(node, ast.Attribute) and node.attr == "argv":
                    errs.append("%s:%d 读取 sys.argv" % (rel, node.lineno))
                elif isinstance(node, ast.If):
                    seg = ast.get_source_segment(src, node) or ""
                    if "__main__" in seg:
                        errs.append("%s:%d 有 `if __name__ == \"__main__\"` 块" % (rel, node.lineno))
    if verbose:
        print("[16] src/ 禁 CLI：%d 处违规" % len(errs))
    return errs


#: 禁止出现在 `src/` 模块级的入口壳函数名（类方法不查；`run_xxx` 这类业务函数名不受限）
_ENTRY_SHELL_NAMES = {"run", "run_job", "run_cli", "main"}


def check_no_entry_shell_in_src(verbose):
    """17) src/ 禁入口壳函数：模块级 `def run/run_job/run_cli/main` 一律判红。

    判据（用户 2026-11-02 规则）：「只要能归这个脚本专有，就搬」——参数默认值、分派、
    print、退出码属入口层，应写在 `scripts/*.py` / `test/*.py` 里；`src/` 只留被进程内
    调用方（`refresh` / `predict` / `stages`）复用的功能函数（`fetch_meta` /
    `build_boards` / `build_universe` …）。类方法（`BacktestEngine.run` 之类）不在检查范围。
    """
    errs = []
    for dirpath, dirnames, filenames in os.walk(SRC):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, _WS)
            try:
                tree = ast.parse(open(p, encoding="utf-8").read())
            except (OSError, SyntaxError):
                continue                                    # 语法问题归第 1 项
            for node in tree.body:                          # 只看模块级：类方法自然跳过
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and node.name in _ENTRY_SHELL_NAMES:
                    errs.append("%s:%d 模块级 `def %s(`——入口壳请放 scripts/ 或 test/"
                                % (rel, node.lineno, node.name))
    if verbose:
        print("[17] src/ 禁入口壳函数：%d 处违规" % len(errs))
    return errs


#: 项目顶层包（`src/` 下的目录名）——规则 B 只查「本包内部 import」的公开名，
#: stdlib / 第三方（numpy/pandas/typing）的 import 不属公开面，不检查。
_PROJECT_PKGS = frozenset(
    d for d in os.listdir(SRC)
    if os.path.isdir(os.path.join(SRC, d)) and d != "__pycache__")

#: 规则 B 的白名单：`(相对 SRC 的路径, 名字)` 刻意不进 `__all__` 的公开名
#: （如历史兼容 re-export）。当前为空——规则 B 只查「本包内 re-export 符号」，
#: 已把跨包工具导入（common.util.io 等）与子模块可见性导入排除，暂无需要豁免的公开名。
_ALL_EXPORT_SKIP = frozenset()


def _lazy_names(node):
    """取 `_LAZY = {"名字": "模块"}` 的键集合（PEP 562 惰性导出；非字面量 dict 返回空）。"""
    v = getattr(node, "value", None)
    if not isinstance(v, ast.Dict):
        return set()
    return {k.value for k in v.keys
            if isinstance(k, ast.Constant) and isinstance(k.value, str)}


def _all_of(node):
    """取 `__all__ = [...]` 的字符串名列表；非字面量列表则返回 None（不校验）。"""
    v = getattr(node, "value", None)
    if not isinstance(v, (ast.List, ast.Tuple)):
        return None
    out = []
    for elt in v.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            out.append(elt.value)
        else:
            return None
    return out


def _is_submodule(mod, name):
    """`name` 是否是 `mod` 包下的直接子模块（.py 文件或含 __init__.py 的子目录）。

    用于区分「子模块可见性导入」（`from pkg import submodule`，不进 `__all__`）
    与「符号 re-export」（`from pkg.mod import symbol`，应进 `__all__`）。
    """
    module_dir = os.path.join(SRC, *mod.split("."))
    if not os.path.isdir(module_dir):
        return False                                   # mod 不是包，name 是符号
    return (os.path.isfile(os.path.join(module_dir, name + ".py"))
            or os.path.isfile(os.path.join(module_dir, name, "__init__.py")))


def check_all_exports(verbose):
    """18) `__all__` 与 import 表一致性：用 ast 静态解析 `src/**/__init__.py`（不 import）。

    规则 A：`__all__` 里每个名字必须在模块内定义/导入过（防「写了没这个符号」）；
    规则 B：模块内「本包内部 import」的非下划线公开名必须进 `__all__`（防「导入了但忘了导出」）。
    白名单 `_ALL_EXPORT_SKIP` 收纳刻意不导出的历史兼容名。
    """
    errs = []
    for dirpath, dirnames, filenames in os.walk(SRC):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in sorted(filenames):
            if name != "__init__.py":
                continue
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, SRC)
            try:
                tree = ast.parse(open(p, encoding="utf-8").read())
            except (OSError, SyntaxError):
                continue                                    # 语法问题归第 1 项
            bound = {}       # name -> 来源（local / module）
            imports = []     # (name, module) 本包内部的非下划线绝对 from import
            all_names = None
            pkg = rel[:-len("__init__.py")].rstrip("/").replace("/", ".")
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        n = alias.asname or alias.name
                        bound[n] = "module"
                        if isinstance(node, ast.ImportFrom) and node.module \
                                and not n.startswith("_") \
                                and not node.module.startswith("."):
                            top = node.module.split(".")[0]
                            if top in _PROJECT_PKGS:
                                imports.append((n, node.module))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                       ast.ClassDef)):
                    bound[node.name] = "local"
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for t in targets:
                        if isinstance(t, ast.Name):
                            bound[t.id] = "local"
                            if t.id == "__all__":
                                all_names = _all_of(node)
                            if t.id == "_LAZY":
                                # PEP 562 惰性导出（2026-11-11）：`_LAZY = {名字: 模块路径}` 里的名字
                                # 由模块级 `__getattr__` 提供，静态看不会出现在 import 表里，
                                # 但它们是真实对外契约，`__all__` 里写了就算已定义。
                                bound.update({n: "lazy" for n in _lazy_names(node)})
            if all_names is None:
                continue                                # 未声明 __all__ 的包不校验
            for n in all_names:
                if n not in bound:
                    errs.append("%s: __all__ 里的 %r 未在模块内定义/导入"
                                % (rel, n))
            for n, mod in imports:
                if n in all_names or (rel, n) in _ALL_EXPORT_SKIP:
                    continue
                # 只查「当前包内 re-export 符号」；跨包工具导入（common.util.io / common.util.gpu 等）
                # 与子模块可见性导入（from pkg import submodule）都不是公开面，跳过。
                if not (mod == pkg or mod.startswith(pkg + ".")):
                    continue
                if _is_submodule(mod, n):
                    continue
                errs.append("%s: 从 %s import 的 %r 未进 __all__" % (rel, mod, n))
    if verbose:
        print("[18] __all__ 一致性：%d 处漂移" % len(errs))
    return errs


# --------------------------------------------------------------------------- #
# 20) 包内 import 名存在性（模块/符号已删、引用还在 → 提交前拦住）
# --------------------------------------------------------------------------- #
#: 白名单：`(相对 SRC 的路径, "模块:名字")`——刻意保留的「导入了但静态解析不到」的情形。
#: 当前为空；要豁免必须写清理由（多数情况应改为真删除引用）。
_IMPORT_NAME_SKIP = frozenset()

#: 模块文件 → 其模块级定义名集合（进程内缓存，静态解析一次）
_MODULE_DEFS = {}


def _module_entry(mod):
    """把点分模块名解析成 `(是否包, 入口文件)`；磁盘上不存在返回 `(False, None)`。"""
    p = os.path.join(SRC, *mod.split("."))
    if os.path.isfile(p + ".py"):
        return False, p + ".py"
    init = os.path.join(p, "__init__.py")
    if os.path.isfile(init):
        return True, init
    return False, None


def _module_defs(path):
    """静态解析一个模块文件的**模块级**定义名（不 import、不执行）。

    收 `def` / `class` / 赋值 / import 别名（含 `if` / `try` 分支里的，兼容可选依赖写法）。
    函数体内的局部名字不算——它们不是模块的公开面。
    """
    if path in _MODULE_DEFS:
        return _MODULE_DEFS[path]
    names = set()
    try:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError):
        _MODULE_DEFS[path] = names
        return names

    def scan(body):
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if a.name != "*":
                        names.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(node.target, ast.Name):
                    names.add(node.target.id)
            elif isinstance(node, (ast.If, ast.Try)):
                scan(node.body)
                scan(getattr(node, "orelse", None) or [])
                for h in (getattr(node, "handlers", None) or []):
                    scan(h.body)
                scan(getattr(node, "finalbody", None) or [])

    scan(tree.body)
    _MODULE_DEFS[path] = names
    return names


def _abs_module(node, rel):
    """把一个 import 语句的目标模块还原成点分绝对名（处理 `from ..x import y` 的相对层级）。"""
    if not node.level:
        return node.module or ""
    pkg = rel.split("/")[:-1]
    drop = node.level - 1
    base = pkg[:len(pkg) - drop] if drop else pkg
    parts = [x for x in base if x]
    if node.module:
        parts.extend(node.module.split("."))
    return ".".join(parts)


def check_import_names(verbose):
    """20) 包内 import 名存在性：静态解析 `src/**/*.py`，核对每个 `from 包 import 名` /
    `import 包.子模块` 的目标**真的在磁盘上**（不 import、不执行，纯 AST + 文件系统）。

    为什么加（2026-11-10）：2026-11-09 宽表换底把 `data.store.panel_cache` 整个模块删了，
    但三处调用点仍写 `from data.store import panel_cache`。第 1 项（语法）与第 2 项（MODULES
    清单 import 体检）都没拦住——语法没问题，那三个模块也不在清单里。结果每轮**线上推理**
    才抛 ImportError，又被失败隔离吞成 `failed` 信号，连发三封失败邮件才发现。
    本项把「模块/符号已删、引用还在」提前到提交前。

    只查 `src/` 顶层包之间的导入（`_PROJECT_PKGS`）；stdlib / 第三方不查。
    白名单 `_IMPORT_NAME_SKIP` 收纳刻意保留的情形（当前为空）。
    """
    errs = []
    for path, rel in _iter_py(SRC, SRC):                 # rel 必须相对 SRC：相对 import 靠它还原
        try:
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read())
        except (OSError, SyntaxError):
            continue                                     # 语法问题归第 1 项
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] not in _PROJECT_PKGS:
                        continue
                    if _module_entry(a.name)[1] is None:
                        errs.append("%s:%d `import %s` —— 模块不存在"
                                    % (rel, node.lineno, a.name))
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = _abs_module(node, rel)
            if not mod or mod.split(".")[0] not in _PROJECT_PKGS:
                continue
            is_pkg, entry = _module_entry(mod)
            if entry is None:
                errs.append("%s:%d `from %s import ...` —— 模块不存在"
                            % (rel, node.lineno, mod))
                continue
            defs = _module_defs(entry)
            if "__getattr__" in defs:                     # 懒加载模块（名字在运行时才出现）
                continue
            for a in node.names:
                if a.name == "*" or (rel, "%s:%s" % (mod, a.name)) in _IMPORT_NAME_SKIP:
                    continue
                if is_pkg and _is_submodule(mod, a.name):
                    continue                              # `from pkg import submodule`
                if a.name in defs:
                    continue
                errs.append("%s:%d `from %s import %s` —— 模块 %s 里没有这个名字"
                            % (rel, node.lineno, mod, a.name, mod))
    if verbose:
        print("[20] 包内 import 名存在性：%d 处引用悬空" % len(errs))
    return errs


def check_sources_registry(verbose):
    """21) 数据集注册表一致性：`data.sources.dataset_registry.validate()`。

    为什么加（2026-11-12 采集层接口统一）：注册表是「数据集 → 源/模块/入口/参数/锚点」的
    唯一真身，`data/refresh.py` 的步骤表与 `scripts/fetch.py` 的分派都从它解析。
    它一旦与代码脱节（改名、加参数、删入口、新增源忘了登记），故障会推迟到线上某一步才爆。
    本项把这件事提前到提交前：入口必须可 import、keyword-only、参数与登记一致、
    返回 `FetchResult`、每个数据集恰好一个 primary、每个取数模块都被登记、锚点逐字一致。
    """
    from data.sources import dataset_registry as registry

    errs = registry.validate()
    if verbose:
        print("[21] 数据集注册表：%d 条登记 / %d 个数据集 / %d 处不一致"
              % (len(registry.ENTRIES), len(registry.datasets()), len(errs)))
    return errs


def check_trigger_units(verbose):
    """22) 线上策略触发声明一致性：`predict/trigger.yaml` ⇄ `deploy/systemd/*.unit`。

    为什么加（2026-11-12）：触发事实原先散在三处——timer 的 `OnCalendar`、service 的
    `ExecStart` 参数、根 `predict.py` 的「无参 = predict/ 下唯一策略」。改一条策略的触发点
    要同步两个文件，漏改的表现是「当天不出信号」或「按旧时点跑」——线上静默漂移，事后
    只能翻日志。现在 YAML 是唯一真身、unit 是渲染产物，本项逐字段比对
    （OnCalendar / Unit / ExecStart 参数 / Persistent / AccuracySec / RandomizedDelaySec /
    TimeoutStartSec / Nice / 日志路径），并反向检查 `deploy/systemd/` 下没有未被声明的
    `quant-inference-*` unit（会成为没人管的定时任务）。
    """
    from inference import trigger

    errs = trigger.check_units()
    if verbose:
        try:
            n = len(trigger.load())
        except SystemExit:
            n = -1
        print("[22] 触发声明：%d 条 / %d 处不一致" % (n, len(errs)))
    return errs


def main():
    ap = argparse.ArgumentParser(description="集成 smoke：语法 + import + 文档锚点 + 数据台账一致性")
    ap.add_argument("--verbose", action="store_true", help="打印逐项明细")
    ap.add_argument("--network", action="store_true",
                    help="追加第 5 项数据源联网抽验（默认跳过，保持离线）")
    args = ap.parse_args()

    require_python()          # 环境不满足时 fail-fast（退出码 2），不白跑下面 23 项

    checks = [
        ("语法", check_syntax),
        ("关键模块 import", check_imports),
        ("文档锚点一致性", check_anchors),
        ("数据台账一致性", check_data_ledger),
        ("关键产物空值断言", check_empty_outputs),
        ("keep 重合检查", check_experiment_overlap),
        ("实验零脚本检查", check_experiment_no_scripts),
        ("等价校验自测", check_equivalence_self_test),
        ("train.yaml 模板同步", check_train_template),
        ("统一因子库", check_factor_library),
        ("股票池时效", check_pool_freshness),
        ("宽表分片自检", check_wide_store),
        ("scripts 白名单", check_scripts_whitelist),
        ("research 依赖边界", check_research_boundaries),
        ("中立层边界", check_layer_boundaries),
        ("因子目录一致性", check_factor_catalog),
        ("src 禁 CLI", check_no_cli_in_src),
        ("src 禁入口壳函数", check_no_entry_shell_in_src),
        ("__all__ 一致性", check_all_exports),
        ("因子面板尾部健康", check_factor_panel_tail),
        ("包内 import 名存在性", check_import_names),
        ("数据集注册表一致性", check_sources_registry),
        ("触发声明一致性", check_trigger_units),
        ("test 目录合规", check_test_dir),
        ("实验目录台账一致性", check_experiment_ledger),
        ("线上交付物候选域", check_predict_scope),
        ("池/指数配置边界", check_pool_index_configs),
        ("研究可复现性", check_research_reproducible),
        ("自动研究边界", check_auto_research_bounds),
        ("docs 零跨册引用", check_doc_cross_links),
        ("docs 索引可达性", check_docs_reachable),
        ("src 目录地图一致性", check_src_doc_map),
    ]
    failed = False
    for name, fn in checks:
        errs = fn(args.verbose)
        if errs:
            failed = True
            print("✗ %s：%d 处问题" % (name, len(errs)))
            for e in errs[:20]:
                print("    - %s" % e)
            if len(errs) > 20:
                print("    ... 另有 %d 处" % (len(errs) - 20))
        else:
            print("✓ %s 通过" % name)

    print("\nsmoke %s" % ("失败，修复前不许 push" if failed else "通过"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
