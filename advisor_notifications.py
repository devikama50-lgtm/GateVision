from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path


def _load_local_env() -> None:
    """Load this project's .env without replacing variables already in the environment."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_load_local_env()


def _value(record: dict, *keys: str) -> str:
    for key in keys:
        value = str(record.get(key, "") or "").strip()
        if value:
            return value
    return ""


def _advisor_message(item: dict) -> tuple[dict, str, str]:
    booking = item.get("booking") or {}
    advisor = item.get("assigned_staff") or {}
    plate = str(item.get("plate", "Unknown vehicle"))
    if booking:
        kind = "Booked vehicle arrival"
        details = [
            f"Customer: {_value(booking, 'customer_name') or 'Not provided'}",
            f"Appointment: {_value(booking, 'appointment_time') or 'Not provided'}",
            f"Service: {_value(booking, 'service_type') or 'Not provided'}",
            f"Vehicle: {_value(booking, 'vehicle_model') or 'Not provided'}",
        ]
    else:
        kind = "Walk-in vehicle arrival"
        details = ["Please attend the customer at the gate."]
    details.insert(0, f"Registration: {plate}")
    return advisor, kind, "\n".join(details)


def _send_email(recipient: str, subject: str, body: str) -> None:
    host = os.getenv("SMTP_HOST", "").strip()
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    sender = os.getenv("SMTP_FROM", username).strip()
    if not all((host, username, password, sender)):
        raise RuntimeError("SMTP is not configured (SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD, SMTP_FROM)")

    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    port = int(os.getenv("SMTP_PORT", "587"))
    timeout = float(os.getenv("NOTIFICATION_TIMEOUT", "10"))
    if os.getenv("SMTP_USE_SSL", "false").lower() in {"1", "true", "yes"}:
        with smtplib.SMTP_SSL(host, port, timeout=timeout, context=ssl.create_default_context()) as client:
            client.login(username, password)
            client.send_message(message)
    else:
        with smtplib.SMTP(host, port, timeout=timeout) as client:
            client.starttls(context=ssl.create_default_context())
            client.login(username, password)
            client.send_message(message)


def notify_assigned_advisors(records: list[dict]) -> list[str]:
    
    issues: list[str] = []
    for item in records:
        if not item.get("plate") or not item.get("assigned_staff"):
            continue
        advisor, kind, details = _advisor_message(item)
        name = _value(advisor, "employee_name") or "Assigned advisor"
        subject = f"{kind}: {item['plate']}"
        body = f"Hello {name},\n\n{kind.lower()} assigned to you.\n\n{details}\n"
        email = _value(advisor, "email", "email_address")
        if email:
            try:
                _send_email(email, subject, body)
            except Exception as error:
                issues.append(f"{name} email: {error}")
        else:
            issues.append(f"{name} email: add an email column/value in staff_details.csv")

    return issues
