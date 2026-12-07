"""Minimal SMTP mailer (Zoho by default). Sends in a background thread."""
from __future__ import annotations

import os
import smtplib
import ssl
import threading
from email.message import EmailMessage
from email.utils import formataddr


def smtp_configured() -> bool:
    return bool(os.getenv("SMTP_USER") and os.getenv("SMTP_PASSWORD"))


def _send(to: str, subject: str, text: str, html: str) -> None:
    host = os.getenv("SMTP_HOST", "smtp.zoho.com")
    port = int(os.getenv("SMTP_PORT", "465"))
    user = os.getenv("SMTP_USER", "")
    sender = os.getenv("SMTP_FROM") or user
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr((os.getenv("SMTP_FROM_NAME", "Mo-Baz"), sender))
    msg["To"] = to
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    ctx = ssl.create_default_context()
    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, context=ctx, timeout=20) as s:
                s.login(user, os.getenv("SMTP_PASSWORD", ""))
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as s:
                s.starttls(context=ctx)
                s.login(user, os.getenv("SMTP_PASSWORD", ""))
                s.send_message(msg)
        print(f"[mail] sent '{subject}'", flush=True)
    except Exception as exc:  # never crash a request because mail failed
        print(f"[mail] failed: {exc}", flush=True)


def send_mail(to: str, subject: str, text: str, html: str) -> None:
    if not smtp_configured():
        print("[mail] SMTP not configured; email not sent", flush=True)
        return
    threading.Thread(target=_send, args=(to, subject, text, html), daemon=True).start()


def send_password_reset(to: str, link: str) -> None:
    text = (
        "Reset your Arabic ITSM Classifier password (valid for 1 hour):\n"
        f"{link}\n\n"
        "لإعادة تعيين كلمة المرور (صالح لمدة ساعة):\n"
        f"{link}\n\n"
        "If you did not request this, ignore this email."
    )
    html = f"""<div style="font-family:system-ui,sans-serif;max-width:520px;margin:auto;padding:24px">
<h2 style="margin:0 0 12px">Arabic ITSM Classifier</h2>
<p>Click below to reset your password. The link is valid for 1 hour.</p>
<p dir="rtl">اضغط على الزر لإعادة تعيين كلمة المرور. الرابط صالح لمدة ساعة.</p>
<p style="margin:24px 0"><a href="{link}" style="background:#0f766e;color:#fff;padding:12px 20px;border-radius:8px;text-decoration:none">Reset password · إعادة التعيين</a></p>
<p style="color:#666;font-size:13px">If you did not request this, ignore this email.</p>
</div>"""
    send_mail(to, "Reset your password · إعادة تعيين كلمة المرور", text, html)
