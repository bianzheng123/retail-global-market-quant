#!/bin/bash
# 每日定时任务入口：主策略训练（回测）
# 由 systemd timer (run-daily.timer) 每天触发，无需手动执行
#
# 2026-11-02 起本脚本**不再抓数**：数据增量更新只由 18:30 的 `predict.py`
# （microcap-live.timer 每日链路）承担——推理入口已收敛为固定链路，抓数五步恒跑，
# 原来给它用的 `--fetch-only` 旁路已删除，因此这里也没有「只抓数」的调用方式。
#
# ⚠️ 顺序陷阱：run-daily.timer 在 18:00 触发，**早于** 18:30 的数据更新。
#    当前训练步恒跳过（`experiment/主线基线/train.yaml` 尚不存在），所以无影响；
#    将来若恢复训练，必须先把 run-daily.timer 调到 19:30 之后，
#    否则训练用的是昨天的数据，产出与数据不一致的结论且无从察觉。
#
# 失败语义（2026-10-26 加）：任一步失败即 exit 1，并在日志里留 ERROR 行。
# 日志落在 log/run_<时间戳>.log（log/ 不入版本库，属工作产物）。
#
# 路径约定：PROJ 由脚本自身位置推导（不再写死绝对路径），可用 TRAIN_YAML 覆盖回测用的实验配置。

set -u
set -o pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$PROJ/.venv/bin/python"
LOG_DIR="$PROJ/log"
TRAIN_YAML="${TRAIN_YAML:-$PROJ/experiment/主线基线/train.yaml}"
mkdir -p "$LOG_DIR"

TS=$(date +%Y%m%d_%H%M%S)
LOG="$LOG_DIR/run_$TS.log"

{
    echo "===== 每日任务开始 $(date '+%F %T') ====="

    # 1. 主策略训练（实验零脚本：读 train.yaml 跑 建池→筛选→合成→回测→策略→报告）
    #    数据由 18:30 的 predict.py 更新，本脚本不抓数（见文件头「顺序陷阱」）。
    echo "--- [1/1] 主策略训练（train.py --config $TRAIN_YAML）---"
    if [ -f "$TRAIN_YAML" ]; then
        if "$PY" "$PROJ/train.py" --config "$TRAIN_YAML"; then
            echo "训练完成"
        else
            RC=$?
            echo "!! ERROR 训练失败（退出码 $RC）"
            echo "===== 每日任务异常结束 $(date '+%F %T') ====="
            exit 1
        fi
    else
        echo "跳过：$TRAIN_YAML 不存在（该实验待建立）"
    fi

    echo "===== 每日任务结束 $(date '+%F %T') ====="
} >> "$LOG" 2>&1
