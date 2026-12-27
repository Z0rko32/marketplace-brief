from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv

from brief_bot.analyzer import DEFAULT_CSV_PATH, PROJECT_ROOT, analyze_sales, load_sales_csv
from brief_bot.llm import generate_brief
from brief_bot.storage import DEFAULT_DB_PATH, log_run
from brief_bot.telegram_sender import send_telegram_brief


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Утренняя сводка по магазину на маркетплейсе → Telegram"
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Путь к CSV с продажами")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Путь к SQLite истории запусков")
    parser.add_argument("--dry-run", action="store_true", help="Не отправлять в Telegram, только вывести сводку")
    parser.add_argument("--no-llm", action="store_true", help="Сформировать сводку шаблоном без вызова LLM")
    return parser


def _ensure_utf8_stdout() -> None:
    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        try:
            reconf(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    if not load_dotenv():
        load_dotenv(PROJECT_ROOT / ".env")

    args = _build_parser().parse_args(argv)
    dry_run = args.dry_run or os.getenv("DRY_RUN", "").strip().lower() in ("1", "true", "yes")

    rows = load_sales_csv(args.csv)
    report = analyze_sales(rows)
    drr = f"{report.overall_drr_pct:.1f}%" if report.overall_drr_pct is not None else "—"
    rev = f"{report.total_revenue:,.0f}".replace(",", " ")
    print(
        f"[1/4] Разбор {args.csv} за {report.report_date}: "
        f"SKU={report.total_skus} (critical={len(report.critical)}, warning={len(report.warning)}, ok={len(report.ok)}) | "
        f"заказы={report.total_orders}, выручка={rev} ₽, ДРР={drr}"
    )

    brief_text, used_fallback, issues = generate_brief(report, use_llm=not args.no_llm)
    if args.no_llm:
        mode = "шаблон без LLM (--no-llm)"
    elif used_fallback:
        mode = "fallback-шаблон"
    else:
        mode = "LLM + пост-чек пройден"
    print(f"[2/4] Сводка готова ({mode})")
    if issues:
        print(f"      Причина/замечания: {'; '.join(issues)}")

    sent_ok, tg_msg = send_telegram_brief(brief_text, dry_run=dry_run)
    print(f"[3/4] Telegram: {tg_msg}")

    try:
        run_id = log_run(
            run_date=report.report_date,
            csv_path=str(args.csv),
            total_skus=report.total_skus,
            problem_count=len(report.problem_signals),
            used_fallback=used_fallback,
            sent_ok=sent_ok,
            brief_text=brief_text,
            db_path=args.db,
        )
        print(f"[4/4] Запуск сохранён в SQLite ({args.db}, id={run_id})")
    except sqlite3.Error as exc:
        print(f"[4/4] SQLite: не удалось сохранить запуск ({exc})")

    print("\n--- Итоговая сводка ---\n")
    print(brief_text)
    return 0 if sent_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
