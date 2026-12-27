from __future__ import annotations

import os

import httpx


def send_telegram_brief(text: str, dry_run: bool = False) -> tuple[bool, str]:
    if dry_run:
        return True, "DRY RUN: отправка в Telegram пропущена"

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False, "Не заданы TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID в .env"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }
    proxy = os.getenv("TELEGRAM_PROXY", "").strip() or None
    try:
        with httpx.Client(timeout=20.0, proxy=proxy) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok"):
                return False, f"Telegram API вернул ошибку: {data}"
        return True, f"Отправлено в Telegram (chat_id={chat_id})"
    except Exception as exc:
        return False, f"Ошибка отправки в Telegram: {exc}"
