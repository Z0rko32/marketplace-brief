from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx

from brief_bot.analyzer import AnalysisReport

SKU_TOKEN_RE = re.compile(r"\b[A-Z]{2,12}-\d{2,4}\b")
DEFAULT_PROMPT_PATH = Path("prompts/brief_system.txt")


def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    return Path(prompt_path).read_text(encoding="utf-8").strip()


def _clean_text(text: str) -> str:
    # Убираем случайную Markdown-разметку, чтобы в Telegram не торчали сырые звёздочки
    return (text or "").replace("**", "").strip()


def verify_brief(
    text: str,
    all_skus: set[str],
    critical_skus: set[str],
    warning_skus: set[str] | None = None,
    ok_skus: set[str] | None = None,
) -> list[str]:
    issues: list[str] = []
    clean = (text or "").strip()
    if not clean:
        return ["пустой ответ LLM"]
    if len(clean) > 3500:
        issues.append(f"слишком длинный текст ({len(clean)} симв., лимит 3500)")

    found_skus = set(SKU_TOKEN_RE.findall(clean))
    hallucinated = sorted(found_skus - all_skus)
    if hallucinated:
        issues.append(f"выдуманные SKU: {', '.join(hallucinated)}")

    if ok_skus:
        false_alarms = sorted(found_skus & ok_skus)
        if false_alarms:
            issues.append(f"ложное упоминание здоровых SKU: {', '.join(false_alarms)}")

    missing_critical = sorted(sku for sku in critical_skus if sku not in clean)
    if missing_critical:
        issues.append(f"пропущены critical SKU: {', '.join(missing_critical)}")

    if warning_skus:
        missing_warning = sorted(sku for sku in warning_skus if sku not in clean)
        if missing_warning:
            issues.append(f"пропущены warning SKU: {', '.join(missing_warning)}")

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
            lines.append(f"• {s.sku} — {'; '.join(s.reasons)} → {s.action}.")
        lines.append("")
    if report.warning:
        lines.append("🟡 На контроль:")
        for s in report.warning:
            lines.append(f"• {s.sku} — {'; '.join(s.reasons)} → {s.action}.")
        lines.append("")
    lines.append(f"🟢 В норме: {len(report.ok)} товаров (вмешательство не требуется).")
    return "\n".join(lines).strip()


def generate_brief(
    report: AnalysisReport,
    prompt_path: Path = DEFAULT_PROMPT_PATH,
    use_llm: bool = True,
) -> tuple[str, bool, list[str]]:
    """Return (brief_text, used_fallback, verification_issues)."""
    if not use_llm:
        return build_fallback_brief(report), True, ["LLM отключена флагом --no-llm"]

    base_url = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "ollama")
    model = os.getenv("LLM_MODEL", "qwen2.5:7b")
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    is_local_ollama = "localhost" in base_url or "127.0.0.1" in base_url

    system_prompt = load_system_prompt(prompt_path)
    payload_data = {
        "report_date": report.report_date,
        "total_skus": report.total_skus,
        "total_orders": report.total_orders,
        "total_revenue": round(report.total_revenue, 0),
        "total_ad_spend": round(report.total_ad_spend, 0),
        "overall_drr_pct": round(report.overall_drr_pct, 1) if report.overall_drr_pct is not None else None,
        "ok_count": len(report.ok),
        "critical": [s.to_dict() for s in report.critical],
        "warning": [s.to_dict() for s in report.warning],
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

    last_issues: list[str] = []
    try:
        with httpx.Client(timeout=timeout) as client:
            for attempt in range(2):
                body: dict = {
                    "model": model,
                    "temperature": 0.2,
                    "messages": messages,
                }
                if is_local_ollama:
                    body["think"] = False
                    body["reasoning_effort"] = "none"
                resp = client.post(f"{base_url}/chat/completions", headers=headers, json=body)
                resp.raise_for_status()
                text = _clean_text(resp.json()["choices"][0]["message"]["content"])
                last_issues = verify_brief(
                    text,
                    all_skus=report.all_skus,
                    critical_skus=report.critical_skus,
                    warning_skus=report.warning_skus,
                    ok_skus=report.ok_skus,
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
                                + ". Верни только готовый текст без комментариев и без **."
                            ),
                        },
                    ]
    except Exception as exc:
        last_issues = [f"ошибка LLM: {exc}"]

    return build_fallback_brief(report), True, last_issues
