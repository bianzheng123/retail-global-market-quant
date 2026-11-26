# -*- coding: utf-8 -*-
"""触发声明读取与 unit 一致性（`src/inference/trigger.py`）自检 — **不联网、不写业务数据**。

覆盖：
  1. 真实仓库的 `predict/trigger.yaml` ⇄ `deploy/systemd/` 逐字段一致（= smoke 第 22 项）；
  2. 缺必填字段时**快速失败**（不许静默跳过，否则那条策略永远不跑也不告警）；
  3. `OnCalendar` 被改坏 → 报差异（时点错了当天就不出信号，这是最贵的错）；
  4. `deploy/systemd/` 下多出未声明的 unit → 报差异（防「没人管的定时任务」）；
  5. 声明指向的策略目录不存在 → 报差异（策略下线后忘改 trigger）；
  6. `exec_args` 的 `--strategy` 与 `strategy` 字段不一致 → 报差异（防手抄错）；
  7. `render()` 输出可直接覆盖用的 unit 文本（含 ExecStart / StandardOutput / OnCalendar）；
  8. **起跑时点不得早于该市场数据就绪时间**（`data_ready.yaml::markets.*.data_ready_at`）、
     缺市场行报错、无参触发必须指向 `DEFAULT_STRATEGY`。

跑法：`python test/inference/test_trigger.py`（`python test/run_all.py` 也会收）。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from inference import trigger  # noqa: E402
from inference.discover import DEFAULT_STRATEGY  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


#: 样例声明：无参触发 + 默认策略名（判据 6 要求「无参 = DEFAULT_STRATEGY」）
_YAML = """version: 1

triggers:
  - strategy: %s
    market: cn
    timer: demo
    service: demo
    on_calendar: "*-*-* 18:30:00"
    persistent: true
    accuracy_sec: "1min"
    randomized_delay_sec: 60
    exec_args: []
    timeout_start_sec: 1800
    nice: 5
    log: log/inference_cn.log
""" % DEFAULT_STRATEGY

_SERVICE = """[Service]
Type=oneshot
WorkingDirectory=%h/retail-ashare-quant
ExecStart=%h/retail-ashare-quant/.venv/bin/python predict.py
StandardOutput=append:%h/retail-ashare-quant/log/inference_cn.log
StandardError=append:%h/retail-ashare-quant/log/inference_cn.log
TimeoutStartSec=1800
Nice=5
"""

_TIMER = """[Timer]
OnCalendar=*-*-* 18:30:00
Persistent=true
AccuracySec=1min
RandomizedDelaySec=60
Unit=demo.service
"""


def _mkws(tmp, *, yaml_text=_YAML, timer_text=_TIMER, service_text=_SERVICE,
          predict_yaml=True, name=DEFAULT_STRATEGY):
    _write(os.path.join(tmp, "predict", "trigger.yaml"), yaml_text)
    _write(os.path.join(tmp, "deploy", "systemd", "demo.timer"), timer_text)
    _write(os.path.join(tmp, "deploy", "systemd", "demo.service"), service_text)
    if predict_yaml:
        _write(os.path.join(tmp, "predict", name, "predict.yaml"), "name: %s\n" % name)
    return tmp


def case_real_repo():
    print("[1] 真实仓库：声明 ⇄ deploy/systemd 一致")
    rows = trigger.describe()
    _check("至少有两条触发（cn + us）", len(rows) >= 2, str(len(rows)))
    by_mkt = {r["market"]: r for r in rows}
    _check("A 股 18:30", by_mkt.get("cn", {}).get("on_calendar") == "*-*-* 18:30:00",
           str(by_mkt.get("cn")))
    _check("美股周二~周六", str(by_mkt.get("us", {}).get("on_calendar", "")).startswith("Tue..Sat"),
           str(by_mkt.get("us", {}).get("on_calendar")))
    _check("A 股无参运行", by_mkt["cn"]["exec"].endswith("predict.py"), by_mkt["cn"]["exec"])
    _check("美股显式点名策略", "--strategy" in by_mkt["us"]["exec"], by_mkt["us"]["exec"])
    errs = trigger.check_units()
    _check("逐字段一致（= smoke 第 22 项）", not errs, " | ".join(errs[:4]))


def case_missing_field():
    print("[2] 缺必填字段快速失败")
    tmp = tempfile.mkdtemp()
    bad = "version: 1\ntriggers:\n  - strategy: demo\n    timer: demo\n    service: demo\n"
    _write(os.path.join(tmp, "predict", "trigger.yaml"), bad)
    try:
        trigger.load(os.path.join(tmp, "predict", "trigger.yaml"))
        _check("缺 on_calendar 应报错", False, "没有抛 SystemExit")
    except SystemExit as e:
        _check("报错指出缺的字段", "on_calendar" in str(e), str(e))


def case_drift():
    print("[3] unit 漂移要被抓到")
    tmp = _mkws(tempfile.mkdtemp())
    _check("干净工作区无差异", trigger.check_units(base=tmp) == [], str(trigger.check_units(base=tmp)))

    # ① 时点被改
    bad_timer = _TIMER.replace("18:30:00", "19:00:00")
    _mkws(tmp, timer_text=bad_timer)
    errs = trigger.check_units(base=tmp)
    _check("OnCalendar 漂移被发现", any("OnCalendar" in e for e in errs), str(errs))

    # ② 多出未声明的 unit
    _mkws(tmp)
    _write(os.path.join(tmp, "deploy", "systemd", "quant-inference-orphan.timer"),
           "[Timer]\nOnCalendar=daily\n")
    errs = trigger.check_units(base=tmp)
    _check("未声明的 unit 被发现", any("未在 predict/trigger.yaml 声明" in e for e in errs), str(errs))
    os.remove(os.path.join(tmp, "deploy", "systemd", "quant-inference-orphan.timer"))

    # ③ 策略目录不存在（策略下线后忘改 trigger）
    tmp2 = _mkws(tempfile.mkdtemp(), predict_yaml=False)
    errs = trigger.check_units(base=tmp2)
    _check("策略目录缺失被发现", any("策略目录不存在" in e for e in errs), str(errs))

    # ④ ExecStart 参数漂移 + --strategy 与 strategy 不一致
    _mkws(tmp, yaml_text=_YAML.replace("exec_args: []", "exec_args: ['--strategy', 'other']"))
    errs = trigger.check_units(base=tmp)
    _check("ExecStart 参数漂移被发现", any("ExecStart 参数" in e for e in errs), str(errs))
    _check("--strategy 与 strategy 不一致被发现",
           any("exec_args --strategy" in e for e in errs), str(errs))


def case_render():
    print("[4] render 输出可用的 unit 文本")
    tmp = _mkws(tempfile.mkdtemp(),
                yaml_text=_YAML.replace("exec_args: []", "exec_args: ['--strategy', 'demo']"))
    t = trigger.load(os.path.join(tmp, "predict", "trigger.yaml"))[0]
    svc, tm = trigger.render(t)
    _check("service 有 ExecStart 与 --strategy", "ExecStart=" in svc and "--strategy demo" in svc, svc)
    _check("service 日志路径来自声明", "log/inference_cn.log" in svc, svc)
    _check("service 超时来自声明", "TimeoutStartSec=1800" in svc, svc)
    _check("timer 有时点与 Unit", "OnCalendar=*-*-* 18:30:00" in tm and "Unit=demo.service" in tm, tm)
    _check("渲染文本带「勿裸改」标记", "trigger.yaml" in svc and "trigger.yaml" in tm)


def case_ready_time():
    print("[5] 起跑时点 ⇄ 市场数据就绪时间（config/inference/data_ready.yaml）")
    ready, errs0 = trigger.data_ready_times()
    _check("data_ready.yaml 可读且 cn/us 都有 data_ready_at",
           not errs0 and {"cn", "us"} <= set(ready), f"{ready} {errs0}")

    # ① 起跑早于就绪时间（cn 18:30 → 15:30）：跑起来也必然判 failed
    early_yaml = _YAML.replace("18:30:00", "15:30:00")
    early_timer = _TIMER.replace("18:30:00", "15:30:00")
    tmp = _mkws(tempfile.mkdtemp(), yaml_text=early_yaml, timer_text=early_timer)
    errs = trigger.check_units(base=tmp)
    _check("起跑早于就绪时间被发现", any("数据就绪时间" in e for e in errs), str(errs))

    # ② 市场在 data_ready.yaml 里没有行（hk）：不给隐形缺省
    hk_yaml = _YAML.replace("market: cn", "market: hk")
    tmp = _mkws(tempfile.mkdtemp(), yaml_text=hk_yaml)
    errs = trigger.check_units(base=tmp)
    _check("缺市场行被发现", any("data_ready_at" in e for e in errs), str(errs))

    # ③ 无参触发但 strategy ≠ 默认策略：无参跑的是写死的那条
    other = "别的策略"
    other_yaml = _YAML.replace("strategy: %s" % DEFAULT_STRATEGY, "strategy: %s" % other)
    tmp = _mkws(tempfile.mkdtemp(), yaml_text=other_yaml, name=other)
    errs = trigger.check_units(base=tmp)
    _check("无参触发未指向默认策略被发现", any("默认策略" in e for e in errs), str(errs))


def main():
    case_real_repo()
    case_missing_field()
    case_drift()
    case_render()
    case_ready_time()
    print("\n全部通过（test/inference/test_trigger.py）")


if __name__ == "__main__":
    main()
