# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md（每日上线邮件通知）

邮件通知模块（通用能力，跨任务复用；2026-11-02 由 `common/util/mail.py` 并入 `src/common/util/`）。
用标准库 smtplib + ssl 通过 QQ 邮箱 SMTP（smtp.qq.com:465 SSL）发送纯文本邮件。

调用方一律走 `from util import mail`，不要再写 `from common.util.mail import ...` 以外的历史路径。

配置读取：工作区根 `.env`（`.gitignore` 已忽略，不入库），键：
  SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASSWORD / MAIL_TO
授权码只存 `.env`，本模块任何日志与异常信息都不得打印授权码 / 正文敏感信息。
"""
import os
from typing import Any
import smtplib
import ssl
from email.header import Header
from email.mime.text import MIMEText

# 工作区根（src/common/util/mail.py -> util -> common -> src -> 工作区根；**四层**，
# 2026-11-12 修：2026-11-11 把 `common/util/mail.py` 搬进 `src/common/util/` 后少算了一层，
# `ENV_PATH` 变成了 `<工作区>/src/.env`（不存在），线上发信会报「缺少 SMTP 配置」）
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_WORKSPACE = os.path.dirname(_SRC)
ENV_PATH = os.path.join(_WORKSPACE, ".env")

# 发送所需配置键（缺一即报错，避免半套配置静默失效）
REQUIRED_KEYS = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "MAIL_TO")


def read_env(path: Any=None) -> Any:
    """解析 .env（每行 KEY=VALUE），返回 dict；文件不存在/读取失败返回 {}。"""
    path = path or ENV_PATH
    out = {}
    if not path or not os.path.exists(path):
        return out
    try:
        with open(path, encoding="utf-8") as file_handle:
            for line in file_handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value_text = line.partition("=")
                out[key.strip()] = value_text.strip().strip('"').strip("'")
    except Exception:  # noqa: BLE001
        pass
    return out


def smtp_config() -> Any:
    """读取 SMTP 配置，返回 (host, port, user, password, to)；缺项抛 RuntimeError。"""
    env = read_env()
    missing = [k for k in REQUIRED_KEYS if not env.get(k)]
    if missing:
        raise RuntimeError("缺少 SMTP 配置（.env）: " + ", ".join(missing))
    try:
        port = int(env["SMTP_PORT"])
    except (TypeError, ValueError):
        raise RuntimeError("SMTP_PORT 非法: %r" % env["SMTP_PORT"])
    return env["SMTP_HOST"], port, env["SMTP_USER"], env["SMTP_PASSWORD"], env["MAIL_TO"]


def send_mail(subject: Any, body_text: Any, to: Any=None) -> Any:
    """发送纯文本邮件，成功返回 True，失败抛异常（异常信息不携带授权码）。

    subject 支持中文（Header 编码）；body_text 为纯文本正文。
    """
    host, port, user, _password, default_to = smtp_config()
    to = to or default_to

    msg = MIMEText(body_text, "plain", "utf-8")
    msg["Subject"] = Header(subject, "utf-8")
    msg["From"] = user
    msg["To"] = to

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL(host, port, context=context, timeout=30) as server:
        server.login(user, _password)
        server.sendmail(user, [to], msg.as_string())
    return True
