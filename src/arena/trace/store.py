"""Guarda trazas en JSONL (fuente de verdad, fácil de versionar) y SQLite (consultas)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from arena.trace.schema import RunTrace

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL NOT NULL,
    cost_usd REAL,
    price_verified INTEGER NOT NULL,
    tokens_in INTEGER NOT NULL,
    cache_read INTEGER NOT NULL,
    cache_write INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    tokens_reasoning INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    first_ttft_ms REAL,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    step INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    t_start REAL NOT NULL,
    t_first_token REAL,
    t_end REAL NOT NULL,
    tokens_in INTEGER NOT NULL,
    cache_read INTEGER NOT NULL,
    cache_write INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    tokens_reasoning INTEGER,
    cost_usd REAL,
    finish_reason TEXT NOT NULL,
    tool_names TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    PRIMARY KEY (run_id, step)
);
"""


class TraceStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.jsonl_path = self.root / "runs.jsonl"
        self.db_path = self.root / "arena.db"

    def _connect(self) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.executescript(_DDL)
        return conn

    def save(self, run: RunTrace) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = run.model_dump_json()
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(payload + "\n")
        tokens = run.tokens
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run.run_id,
                        run.task_id,
                        run.provider,
                        run.model_id,
                        run.status,
                        run.started_at,
                        run.ended_at,
                        run.cost_usd,
                        int(run.price_verified),
                        tokens["in"],
                        tokens["cache_read"],
                        tokens["cache_write"],
                        tokens["out"],
                        tokens["reasoning"],
                        run.latency_ms,
                        run.first_ttft_ms,
                        payload,
                    ),
                )
                conn.execute("DELETE FROM steps WHERE run_id = ?", (run.run_id,))
                conn.executemany(
                    "INSERT INTO steps VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        (
                            s.run_id,
                            s.step,
                            s.provider,
                            s.model_id,
                            s.t_start,
                            s.t_first_token,
                            s.t_end,
                            s.tokens_in,
                            s.cache_read,
                            s.cache_write,
                            s.tokens_out,
                            s.tokens_reasoning,
                            s.cost_usd,
                            s.finish_reason,
                            json.dumps([c.tool_name for c in s.tool_calls]),
                            s.request_hash,
                        )
                        for s in run.steps
                    ],
                )
        finally:
            conn.close()

    def load_jsonl(self) -> list[RunTrace]:
        if not self.jsonl_path.exists():
            return []
        lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
        return [RunTrace.model_validate_json(line) for line in lines if line.strip()]

    def load_db(self, run_id: str) -> RunTrace | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return RunTrace.model_validate_json(str(row[0]))
