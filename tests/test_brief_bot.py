from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from brief_bot.analyzer import SalesRow, analyze_sales, load_sales_csv
from brief_bot.llm import build_fallback_brief, generate_brief, verify_brief
from brief_bot.main import main
from brief_bot.storage import log_run
from brief_bot.telegram_sender import send_telegram_brief, split_telegram_chunks


def test_load_and_analyze_sample_sales_csv():
    csv_path = Path(__file__).resolve().parent.parent / "data" / "sales.csv"
    rows = load_sales_csv(csv_path)
    assert len(rows) == 42

    report = analyze_sales(rows)
    assert report.report_date == "16.12.2026"
    assert report.total_skus == 14
    assert report.total_orders == 383
    assert report.total_revenue == 196258.0
    assert report.overall_drr_pct is not None and 13.0 < report.overall_drr_pct < 14.0

    by_sku = {s.sku: s for s in report.signals}

    # Double alert (low stock + high DRR) -> critical + restock qty calculated
    assert by_sku["PILLOW-04"].severity == "critical"
    assert len(by_sku["PILLOW-04"].reasons) >= 2
    assert by_sku["PILLOW-04"].restock_14d_qty == 330

    # Growing low-stock SKU with healthy DRR gets price-raise + restock hint in fallback (not blind ad cut)
    assert by_sku["MUG-12"].severity == "critical"
    assert by_sku["MUG-12"].restock_14d_qty == 270
    assert "приподнять цену" in by_sku["MUG-12"].fallback_action

    # Edge case: 0 orders and 0 revenue with active ad spend -> critical, no ZeroDivisionError
    assert by_sku["CLOCK-14"].severity == "critical"
    assert by_sku["CLOCK-14"].drr_pct is None
    assert any("0 заказов" in r for r in by_sku["CLOCK-14"].reasons)
    assert by_sku["CLOCK-14"].fallback_action.count("проверить") == 1

    # High DRR -> warning
    assert by_sku["CANDLE-07"].severity == "warning"
    assert by_sku["VASE-09"].severity == "warning"

    # Sharp order drop DoD -> warning
    assert by_sku["LAMP-01"].severity == "warning"
    assert by_sku["FRAME-11"].severity == "warning"

    # 7 healthy control SKUs -> 0 false positives
    healthy = {"TOWEL-03", "PLAID-02", "BASKET-05", "TRAY-06", "MAT-08", "JAR-10", "HOOK-13"}
    assert report.ok_skus == healthy

    # LLM payload must NOT pass hardcoded fallback_action
    assert "fallback_action" not in by_sku["MUG-12"].to_llm_dict()
    assert "action" not in by_sku["MUG-12"].to_llm_dict()
    assert by_sku["MUG-12"].to_llm_dict()["orders_trend"] == [24, 25, 26]


def test_parse_cp1251_semicolon_short_date_and_trailing_comma(tmp_path: Path):
    csv_file = tmp_path / "excel_ru.csv"
    content = (
        "DATE;SKU;ЗАКАЗЫ;ВЫРУЧКА;РЕКЛАМА;ОСТАТОК;\n"
        "06.10;LAMP-01;42;31 500;2 900;1 200;\n"
    )
    csv_file.write_bytes(content.encode("cp1251"))
    rows = load_sales_csv(csv_file, today=date(2026, 10, 7))
    assert len(rows) == 1
    assert rows[0].dt == date(2026, 10, 6)
    assert rows[0].revenue == 31500.0
    assert rows[0].ad_spend == 2900.0
    assert rows[0].stock == 1200


def test_parse_short_date_dec_to_jan_year_boundary(tmp_path: Path):
    csv_file = tmp_path / "newyear.csv"
    csv_file.write_text(
        "DATE,SKU,ЗАКАЗЫ,ВЫРУЧКА,РЕКЛАМА,ОСТАТОК\n"
        "30.12,LAMP-01,20,10000,1000,200\n"
        "31.12,LAMP-01,22,11000,1000,178\n"
        "01.01,LAMP-01,18,9000,900,160\n",
        encoding="utf-8",
    )
    rows = load_sales_csv(csv_file, today=date(2027, 1, 2))
    dates = [r.dt for r in rows]
    assert dates == [date(2026, 12, 30), date(2026, 12, 31), date(2027, 1, 1)]


def test_missing_required_columns_and_negative_values_raise(tmp_path: Path):
    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("DATE,SKU,ЗАКАЗЫ,ВЫРУЧКА,РЕКЛАМА,ОСТАТКИ\n16.12.2026,A-01,5,1000,100,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ОСТАТОК"):
        load_sales_csv(bad_cols)

    neg = tmp_path / "neg.csv"
    neg.write_text("DATE,SKU,ЗАКАЗЫ,ВЫРУЧКА,РЕКЛАМА,ОСТАТОК\n16.12.2026,A-01,-1,1000,100,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="отрицательными"):
        load_sales_csv(neg)


def test_analyzer_aggregates_duplicates_isolates_missing_latest_day_and_flags_zero_stock():
    rows = [
        # Duplicate (SKU, DATE) — e.g. FBO + FBS warehouses on same day
        SalesRow(date(2026, 12, 16), "DUP-01", 10, 5000, 400, 100),
        SalesRow(date(2026, 12, 16), "DUP-01", 5, 2500, 200, 100),
        # SKU disappeared on latest date — must NOT inflate 16.12 shop totals
        SalesRow(date(2026, 12, 15), "GONE-02", 50, 99999, 5000, 10),
        # Zero stock with zero orders — must be critical out-of-stock, not ok
        SalesRow(date(2026, 12, 16), "OOS-03", 0, 0, 0, 0),
    ]
    report = analyze_sales(rows)
    assert report.total_orders == 15
    assert report.total_revenue == 7500.0

    by_sku = {s.sku: s for s in report.signals}
    assert by_sku["DUP-01"].orders == 15
    assert by_sku["DUP-01"].severity == "ok"
    assert by_sku["GONE-02"].severity == "warning"
    assert any("нет данных" in r for r in by_sku["GONE-02"].reasons)
    assert by_sku["OOS-03"].severity == "critical"
    assert any("out-of-stock" in r for r in by_sku["OOS-03"].reasons)


def test_verify_brief_catches_lowercase_substring_false_alarm_and_missing_numbers():
    rows = [
        SalesRow(date(2026, 12, 15), "LAMP-1", 20, 10000, 1000, 300),
        SalesRow(date(2026, 12, 16), "LAMP-1", 20, 10000, 2500, 280),
        SalesRow(date(2026, 12, 16), "LAMP-10", 10, 5000, 400, 200),
    ]
    report = analyze_sales(rows)

    good = "Утренняя сводка: 30 заказов. 🟡 На контроль: LAMP-1 — ДРР 25.0% → снизить ставки. 🟢 В норме: 1 товаров."
    assert verify_brief(good, report.all_skus, report.critical_skus, report.warning_skus, report.ok_skus, report=report) == []

    # LAMP-10 must NOT satisfy LAMP-1, lowercase fake-99 must be caught, missing numbers must be caught
    bad = "🟡 На контроль: LAMP-10 и fake-99 — всё плохо."
    issues = verify_brief(bad, report.all_skus, report.critical_skus, report.warning_skus, report.ok_skus, report=report)
    assert any("FAKE-99" in i for i in issues)
    assert any("LAMP-10" in i for i in issues)
    assert any("пропущены warning SKU: LAMP-1" in i for i in issues)
    assert any("числа заказов" in i for i in issues)
    assert any("ДРР 25.0%" in i for i in issues)


def test_generate_brief_retries_once_and_passes():
    rows = [
        SalesRow(date(2026, 12, 15), "TEST-01", 10, 10000, 1000, 20),
        SalesRow(date(2026, 12, 16), "TEST-01", 10, 10000, 2500, 10),
    ]
    report = analyze_sales(rows)

    bad_resp = MagicMock(status_code=200)
    bad_resp.json.return_value = {"choices": [{"message": {"content": "Проблема с FAKE-99."}}]}
    good_resp = MagicMock(status_code=200)
    good_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": (
                        "Утренняя сводка: 10 заказов. "
                        "🔴 Срочно: **TEST-01** — ДРР 25.0% и остатка на 1.0 дн. → снизить ставки. "
                        "🟢 В норме: 0 товаров."
                    )
                }
            }
        ]
    }

    with patch("brief_bot.llm.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.post.side_effect = [bad_resp, good_resp]
        text, used_fallback, issues = generate_brief(report, use_llm=True)

    assert used_fallback is False
    assert issues == []
    assert "TEST-01" in text
    assert "**" not in text


def test_generate_brief_omits_ollama_fields_for_cloud_api(monkeypatch):
    rows = [
        SalesRow(date(2026, 12, 15), "TEST-01", 10, 10000, 1000, 20),
        SalesRow(date(2026, 12, 16), "TEST-01", 10, 10000, 2500, 10),
    ]
    report = analyze_sales(rows)

    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": (
                        "Утренняя сводка: 10 заказов. "
                        "🔴 Срочно: TEST-01 — ДРР 25.0% и остатка на 1.0 дн. → снизить ставки. "
                        "🟢 В норме: 0 товаров."
                    )
                }
            }
        ]
    }

    with patch("brief_bot.llm.httpx.Client") as mock_client:
        post_mock = mock_client.return_value.__enter__.return_value.post
        post_mock.return_value = ok_resp
        text, used_fallback, issues = generate_brief(report, use_llm=True)

    assert used_fallback is False
    assert issues == []
    sent_json = post_mock.call_args.kwargs["json"]
    assert "think" not in sent_json
    assert "reasoning_effort" not in sent_json
    assert sent_json["model"] == "gpt-4o-mini"


def test_generate_brief_falls_back_on_offline_llm_and_missing_prompt(tmp_path: Path):
    rows = [
        SalesRow(date(2026, 12, 15), "TEST-01", 10, 10000, 1000, 20),
        SalesRow(date(2026, 12, 16), "TEST-01", 10, 10000, 2500, 10),
    ]
    report = analyze_sales(rows)
    assert "TEST-01" in build_fallback_brief(report)

    # Missing prompt path must NOT crash — must gracefully fall back
    text_missing, fb_missing, _ = generate_brief(report, prompt_path=tmp_path / "nope.txt", use_llm=True)
    assert fb_missing is True and "TEST-01" in text_missing

    with patch("brief_bot.llm.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.post.side_effect = httpx.ConnectError("offline")
        text, used_fallback, issues = generate_brief(report, use_llm=True)
    assert used_fallback is True
    assert "TEST-01" in text
    assert any("недоступна" in i for i in issues)


def test_telegram_sender_masks_token_and_splits_long_messages(monkeypatch):
    # Chunking > 4096 chars
    long_text = "\n".join(f"• SKU-{i:03d} — строка проверки лимита Telegram" for i in range(160))
    chunks = split_telegram_chunks(long_text, limit=4096)
    assert len(chunks) >= 2
    assert all(len(c) <= 4096 for c in chunks)

    # Secret token must NEVER leak in error message on network failure
    secret_token = "000000:TEST_TOKEN_FAKE"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")

    with patch("brief_bot.telegram_sender.httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.post.side_effect = httpx.ConnectError(
            f"Failed connecting to https://api.telegram.org/bot{secret_token}/sendMessage"
        )
        ok, msg = send_telegram_brief("Тест", dry_run=False)

    assert ok is False
    assert secret_token not in msg
    assert "***" in msg


def test_cli_runs_from_different_cwd_without_llm(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db_file = tmp_path / "run.db"
    code = main(["--no-llm", "--dry-run", "--db", str(db_file)])
    assert code == 0
    assert db_file.exists()


def test_sqlite_log_run_persists(tmp_path: Path):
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
