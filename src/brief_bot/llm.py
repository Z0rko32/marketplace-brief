from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from brief_bot.analyzer import PROJECT_ROOT, AnalysisReport

DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "brief_system.txt"
MAX_BRIEF_CHARS = 1800
SKU_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-zА-Яа-яЁё]{2,12}[-_]\d{1,6}(?![A-Za-z0-9_-])")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}


def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    return Path(prompt_path).read_text(encoding="utf-8").strip()


def _clean_text(text: str) -> str:
    cleaned = (text or "").replace("**", "").replace("`", "")
    cleaned = re.sub(r"(?m)^#{1,6}\s+", "", cleaned)
    return cleaned.strip()


def _is_local_ollama(base_url: str) -> bool:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host in _LOCAL_HOSTS or parsed.port == 11434


def _contains_sku(text: str, sku: str) -> bool:
    pattern = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(sku)}(?![A-Za-z0-9_-])", re.IGNORECASE)
    return bool(pattern.search(text))


def _contains_number(text: str, value: float, allow_int: bool = True) -> bool:
    normalized = text.replace("\u00a0", "").replace(" ", "").replace(",", ".")
    candidates = {f"{value:.1f}"}
    if allow_int:
        candidates.add(f"{round(value):.0f}")
    if value == int(value):
        candidates.add(str(int(value)))
    return any(re.search(rf"(?<!\d){re.escape(c)}(?!\d)", normalized) for c in candidates)


def verify_brief(
    text: str,
    all_skus: set[str],
    critical_skus: set[str],
    warning_skus: set[str] | None = None,
    ok_skus: set[str] | None = None,
    report: AnalysisReport | None = None,
) -> list[str]:
    issues: list[str] = []
    clean = (text or "").strip()
    if not clean:
        return ["пустой ответ LLM"]
    if len(clean) > MAX_BRIEF_CHARS:
        issues.append(f"слишком длинный текст ({len(clean)} симв., лимит {MAX_BRIEF_CHARS})")

    all_upper = {s.upper() for s in all_skus}
    found_upper = {tok.upper() for tok in SKU_TOKEN_RE.findall(clean)}

    hallucinated = sorted(found_upper - all_upper)
    if hallucinated:
        issues.append(f"выдуманные SKU: {', '.join(hallucinated)}")

    if ok_skus:
        false_alarms = sorted(sku for sku in ok_skus if _contains_sku(clean, sku))
        if false_alarms:
            issues.append(f"ложное упоминание здоровых SKU: {', '.join(false_alarms)}")

    missing_critical = sorted(sku for sku in critical_skus if not _contains_sku(clean, sku))
    if missing_critical:
        issues.append(f"пропущены critical SKU: {', '.join(missing_critical)}")

    if warning_skus:
        missing_warning = sorted(sku for sku in warning_skus if not _contains_sku(clean, sku))
        if missing_warning:
            issues.append(f"пропущены warning SKU: {', '.join(missing_warning)}")

    # Сверка ключевых цифр (чтобы LLM не искажала итоги и главные метрики)
    if report is not None:
        if not _contains_number(clean, float(report.total_orders)):
            issues.append(f"в тексте нет точного числа заказов ({report.total_orders})")
        if not _contains_number(clean, float(len(report.ok))):
            issues.append(f"в тексте нет числа здоровых товаров ({len(report.ok)})")
        for sig in report.problem_signals:
            if sig.drr_pct is not None and sig.drr_pct > 15.0:
                if not _contains_number(clean, sig.drr_pct):
                    issues.append(f"для {sig.sku} потерян ДРР {sig.drr_pct:.1f}%")
            if sig.days_of_stock is not None and sig.days_of_stock < 7.0 and sig.stock > 0:
                if not _contains_number(clean, sig.days_of_stock):
                    issues.append(f"для {sig.sku} потерян остаток в днях {sig.days_of_stock:.1f}")
            if sig.revenue <= 0 and sig.ad_spend > 0:
                if not _contains_number(clean, sig.ad_spend):
                    issues.append(f"для {sig.sku} потерян расход рекламы {sig.ad_spend:.0f}")

    return issues


def _fmt_rub(amount: float) -> str:
    return f"{amount:,.0f}".replace(",", " ")


def build_fallback_brief(report: AnalysisReport) -> str:
    drr_part = f", общий ДРР {report.overall_drr_pct:.1f}%" if report.overall_drr_pct is not None else ""
    lines = [
        f"Утренняя сводка за {report.report_date}: "
        f"{report.total_orders} заказов, выручка {_fmt_rub(report.total_revenue)} ₽{drr_part}.",
        f"Требуют внимания {len(report.problem_signals)} из {report.total_skus} SKU.",
        "",
    ]
    if report.critical:
        lines.append("🔴 Срочно:")
        for s in report.critical:
            lines.append(f"• {s.sku} — {'; '.join(s.reasons)} → {s.fallback_action}.")
        lines.append("")
    if report.warning:
        lines.append("🟡 На контроль:")
        for s in report.warning:
            lines.append(f"• {s.sku} — {'; '.join(s.reasons)} → {s.fallback_action}.")
        lines.append("")
    lines.append(f"🟢 В норме: {len(report.ok)} товаров (вмешательство не требуется).")
    return "\n".join(lines).strip()


def _parse_timeout(raw: str) -> float:
    try:
        val = float((raw or "").strip() or "60")
        return max(5.0, val)
    except ValueError:
        return 60.0


def generate_brief(
    report: AnalysisReport,
    prompt_path: Path = DEFAULT_PROMPT_PATH,
    use_llm: bool = True,
) -> tuple[str, bool, list[str]]:
    """Return (brief_text, used_fallback, verification_issues)."""
    if not use_llm:
        return build_fallback_brief(report), False, []

    base_url = (os.getenv("LLM_BASE_URL") or "http://127.0.0.1:11434/v1").strip().rstrip("/")
    api_key = (os.getenv("LLM_API_KEY") or "ollama").strip()
    model = (os.getenv("LLM_MODEL") or "qwen2.5:7b").strip()
    timeout = _parse_timeout(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    local_ollama = _is_local_ollama(base_url)

    last_issues: list[str] = []
    try:
        system_prompt = load_system_prompt(prompt_path)
        payload_data = {
            "report_date": report.report_date,
            "total_skus": report.total_skus,
            "total_orders": report.total_orders,
            "total_revenue": round(report.total_revenue),
            "total_ad_spend": round(report.total_ad_spend),
            "overall_drr_pct": round(report.overall_drr_pct, 1) if report.overall_drr_pct is not None else None,
            "ok_count": len(report.ok),
            "critical": [s.to_llm_dict() for s in report.critical],
            "warning": [s.to_llm_dict() for s in report.warning],
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Данные за последний день (JSON):\n"
                + json.dumps(payload_data, ensure_ascii=False, indent=2),
            },
        ]

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        with httpx.Client(timeout=timeout) as client:
            for attempt in range(2):
                body: dict = {
                    "model": model,
                    "temperature": 0.25,
                    "messages": messages,
                }
                if local_ollama:
                    body["think"] = False
                    body["reasoning_effort"] = "none"

                resp = client.post(f"{base_url}/chat/completions", headers=headers, json=body)
                # Если локальный OpenAI-совместимый сервер (LM Studio / vLLM) не знает think — повторяем без них
                if resp.status_code == 400 and local_ollama and "think" in body:
                    body.pop("think", None)
                    body.pop("reasoning_effort", None)
                    resp = client.post(f"{base_url}/chat/completions", headers=headers, json=body)

                resp.raise_for_status()
                choices = resp.json().get("choices") or []
                raw_content = (choices[0].get("message") or {}).get("content") if choices else ""
                text = _clean_text(str(raw_content or ""))

                last_issues = verify_brief(
                    text,
                    all_skus=report.all_skus,
                    critical_skus=report.critical_skus,
                    warning_skus=report.warning_skus,
                    ok_skus=report.ok_skus,
                    report=report,
                )
                if not last_issues:
                    return text, False, []
                if attempt == 0:
                    messages = [
                        *messages,
                        {"role": "assistant", "content": text},
                        {
                            "role": "user",
                            "content": (
                                "Исправь сводку. Ошибки проверки: "
                                + "; ".join(last_issues)
                                + ". Верни только готовый текст без комментариев и без Markdown."
                            ),
                        },
                    ]
    except httpx.ConnectError:
        if local_ollama:
            last_issues = [
                f"локальная LLM недоступна по {base_url} "
                "(запусти Ollama, либо укажи облачный API в .env, либо используй --no-llm)"
            ]
        else:
            last_issues = [f"не удалось подключиться к LLM API ({base_url})"]
    except httpx.HTTPStatusError as exc:
        detail = ""
        try:
            err_body = exc.response.json()
            detail = str((err_body.get("error") or {}).get("message") or "")
        except Exception:
            detail = exc.response.text[:160].strip()
        if exc.response.status_code == 404 and local_ollama:
            last_issues = [f"модель {model!r} не найдена в Ollama (выполни: ollama pull {model})"]
        else:
            last_issues = [f"ошибка LLM HTTP {exc.response.status_code}: {detail or exc.response.reason_phrase}"]
    except Exception as exc:
        last_issues = [f"ошибка LLM: {exc}"]

    return build_fallback_brief(report), True, last_issues
