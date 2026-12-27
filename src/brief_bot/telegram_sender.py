from __future__ import annotations

import os

import httpx

TELEGRAM_MAX_LEN = 4096


def _mask_token(message: str, token: str) -> str:
    if not token:
        return message
    return message.replace(token, "***")


def split_telegram_chunks(text: str, limit: int = TELEGRAM_MAX_LEN) -> list[str]:
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= limit:
        return [clean]

    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for line in clean.splitlines():
        while len(line) > limit:
            if current:
                chunks.append("\n".join(current))
                current, cur_len = [], 0
            chunks.append(line[:limit])
            line = line[limit:]
        extra = len(line) + (1 if current else 0)
        if cur_len + extra > limit:
            chunks.append("\n".join(current))
            current = [line]
            cur_len = len(line)
        else:
            current.append(line)
            cur_len += extra
    if current:
        chunks.append("\n".join(current))
    return chunks


def send_telegram_brief(text: str, dry_run: bool = False) -> tuple[bool, str]:
    if dry_run:
        return True, "DRY RUN: отправка в Telegram пропущена"

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False, "Не заданы TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID в .env"

    chunks = split_telegram_chunks(text)
    if not chunks:
        return False, "Пустой текст сводки — нечего отправлять"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    proxy = os.getenv("TELEGRAM_PROXY", "").strip() or None
    try:
        with httpx.Client(timeout=20.0, proxy=proxy) as client:
            for part in chunks:
                payload = {
                    "chat_id": chat_id,
                    "text": part,
                    "disable_web_page_preview": True,
                }
                resp = client.post(url, json=payload)
                if resp.status_code >= 400:
                    desc = ""
                    try:
                        desc = str(resp.json().get("description") or "")
                    except Exception:
                        desc = resp.reason_phrase
                    return False, f"Telegram API HTTP {resp.status_code}: {desc}"
                data = resp.json()
                if not data.get("ok"):
                    return False, f"Telegram API вернул ошибку: {data.get('description') or data}"
        suffix = f" ({len(chunks)} ч.)" if len(chunks) > 1 else ""
        return True, f"Отправлено в Telegram (chat_id={chat_id}){suffix}"
    except Exception as exc:
        return False, f"Ошибка отправки в Telegram: {_mask_token(str(exc), token)}"
