from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

from brief_bot.analyzer import SalesRow, analyze_sales, load_sales_csv
from brief_bot.llm import build_fallback_brief, generate_brief, verify_brief
from brief_bot.storage import log_run


def test_load_and_analyze_sample_sales_csv():
    csv_path = Path(__file__).resolve().parent.parent / "data" / "sales.csv"
    rows = load_sales_csv(csv_path)
    assert len(rows) == 42

    report = analyze_sales(rows)
    assert report.report_date == "16.12.2026"
    assert report.total_skus == 14
    assert report.total_orders == 383
    assert report.total_revenue == 195290.0
    assert report.overall_drr_pct is not None and 12.5 < report.overall_drr_pct < 13.5

    by_sku = {s.sku: s for s in report.signals}

    # Double alert (low stock + high DRR) -> critical
    assert by_sku["PILLOW-04"].severity == "critical"
    assert len(by_sku["PILLOW-04"].reasons) >= 2

    # Edge case: 0 orders and 0 revenue with active ad spend -> critical, no ZeroDivisionError, no duplicate action
    assert by_sku["CLOCK-14"].severity == "critical"
    assert by_sku["CLOCK-14"].drr_pct is None
    assert any("0 заказов" in r for r in by_sku["CLOCK-14"].reasons)
    assert by_sku["CLOCK-14"].action.count("проверить") == 1

    # Low stock < 4 days -> critical
    assert by_sku["MUG-12"].severity == "critical"

    # High DRR -> warning
    assert by_sku["CANDLE-07"].severity == "warning"
    assert by_sku["VASE-09"].severity == "warning"

    # Sharp order drop DoD -> warning
    assert by_sku["LAMP-01"].severity == "warning"
    assert by_sku["FRAME-11"].severity == "warning"

    # 7 healthy control SKUs -> 0 false positives
    healthy = {"TOWEL-03", "PLAID-02", "BASKET-05", "TRAY-06", "MAT-08", "JAR-10", "HOOK-13"}
    assert report.ok_skus == healthy


def test_parse_pdf_short_date_semicolon_and_spaced_numbers(tmp_path: Path):
    csv_file = tmp_path / "excel_ru.csv"
    csv_file.write_text(
        "DATE;SKU;ЗАКАЗЫ;ВЫРУЧКА;РЕКЛАМА;ОСТАТОК\n"
        "06.10;LAMP-01;42;31 500;2 900;1 200\n",
        encoding="utf-8-sig",
    )
    rows = load_sales_csv(csv_file)
    assert len(rows) == 1
    assert rows[0].dt.day == 6 and rows[0].dt.month == 10
    assert rows[0].revenue == 31500.0
    assert rows[0].ad_spend == 2900.0
    assert rows[0].stock == 1200


def test_verify_brief_catches_hallucinated_missing_and_false_alarm_skus():
    all_skus = {"PILLOW-04", "CLOCK-14", "CANDLE-07", "TOWEL-03"}
    critical = {"PILLOW-04", "CLOCK-14"}
    warning = {"CANDLE-07"}
    ok = {"TOWEL-03"}

    good = "🔴 Срочно: PILLOW-04, CLOCK-14. 🟡 На контроль: CANDLE-07. 🟢 В норме: 1 товар."
    assert verify_brief(good, all_skus, critical, warning, ok) == []

    bad = "Срочно: PILLOW-04, здоровый TOWEL-03 и выдуманный FAKE-99."
    issues = verify_brief(bad, all_skus, critical, warning, ok)
    assert any("FAKE-99" in i for i in issues)
    assert any("TOWEL-03" in i for i in issues)
    assert any("CLOCK-14" in i for i in issues)
    assert any("CANDLE-07" in i for i in issues)


def test_generate_brief_retries_once_and_passes():
    rows = [
        SalesRow(date(2026, 12, 15), "TEST-01", 10, 10000, 1000, 20),
        SalesRow(date(2026, 12, 16), "TEST-01", 10, 10000, 2500, 10),
    ]
    report = analyze_sales(rows)
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "brief_system.txt"

    bad_resp = MagicMock()
    bad_resp.json.return_value = {"choices": [{"message": {"content": "Проблема с FAKE-99."}}]}
    good_resp = MagicMock()
    good_resp.json.return_value = {
        "choices": [{"message": {"content": "🔴 Срочно: **TEST-01** — ДРР 25% и мало остатка → снизить ставки."}}]
    }

    with patch("brief_bot.llm.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.post.side_effect = [bad_resp, good_resp]
        text, used_fallback, issues = generate_brief(report, prompt_path=prompt_path, use_llm=True)

    assert used_fallback is False
    assert issues == []
    assert "TEST-01" in text
    assert "**" not in text


def test_generate_brief_falls_back_when_llm_unavailable():
    rows = [
        SalesRow(date(2026, 12, 15), "TEST-01", 10, 10000, 1000, 20),
        SalesRow(date(2026, 12, 16), "TEST-01", 10, 10000, 2500, 10),
    ]
    report = analyze_sales(rows)
    fallback = build_fallback_brief(report)
    assert "TEST-01" in fallback

    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "brief_system.txt"
    with patch("brief_bot.llm.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.post.side_effect = httpx.ConnectError("offline")
        text, used_fallback, issues = generate_brief(report, prompt_path=prompt_path, use_llm=True)
    assert used_fallback is True
    assert "TEST-01" in text
    assert any("ошибка LLM" in i for i in issues)


def test_generate_brief_omits_ollama_think_field_for_cloud_api(monkeypatch):
    rows = [
        SalesRow(date(2026, 12, 15), "TEST-01", 10, 10000, 1000, 20),
        SalesRow(date(2026, 12, 16), "TEST-01", 10, 10000, 2500, 10),
    ]
    report = analyze_sales(rows)
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "brief_system.txt"

    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    ok_resp = MagicMock()
    ok_resp.json.return_value = {
        "choices": [{"message": {"content": "🔴 Срочно: TEST-01 — высокий ДРР и мало остатка → снизить ставки."}}]
    }

    with patch("brief_bot.llm.httpx.Client") as mock_client:
        post_mock = mock_client.return_value.__enter__.return_value.post
        post_mock.return_value = ok_resp
        text, used_fallback, issues = generate_brief(report, prompt_path=prompt_path, use_llm=True)

    assert used_fallback is False
    assert issues == []
    assert "TEST-01" in text
    sent_json = post_mock.call_args.kwargs["json"]
    assert "think" not in sent_json
    assert sent_json["model"] == "gpt-4o-mini"


def test_sqlite_log_run_persists(tmp_path: Path):
    import sqlite3

    db_file = tmp_path / "history.db"
    run_id = log_run(
        run_date="16.12.2026",
        csv_path="data/sales.csv",
        total_skus=14,
        problem_count=7,
        used_fallback=False,
        sent_ok=True,
        brief_text="Тестовая сводка",
        db_path=db_file,
    )
    assert run_id == 1
    with sqlite3.connect(db_file) as conn:
        row = conn.execute("SELECT run_date, problem_count, sent_ok FROM brief_runs WHERE id = 1").fetchone()
    assert row == ("16.12.2026", 7, 1)
