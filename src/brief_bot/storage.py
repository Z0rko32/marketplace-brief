from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from brief_bot.analyzer import PROJECT_ROOT

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "history.db"


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS brief_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_date TEXT NOT NULL,
                    csv_path TEXT NOT NULL,
                    total_skus INTEGER NOT NULL,
                    problem_count INTEGER NOT NULL,
                    used_fallback INTEGER NOT NULL,
                    sent_ok INTEGER NOT NULL,
                    brief_text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )


def log_run(
    run_date: str,
    csv_path: str,
    total_skus: int,
    problem_count: int,
    used_fallback: bool,
    sent_ok: bool,
    brief_text: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO brief_runs (
                    run_date, csv_path, total_skus, problem_count,
                    used_fallback, sent_ok, brief_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_date,
                    str(csv_path),
                    int(total_skus),
                    int(problem_count),
                    int(used_fallback),
                    int(sent_ok),
                    brief_text,
                    now,
                ),
            )
            return int(cur.lastrowid)
