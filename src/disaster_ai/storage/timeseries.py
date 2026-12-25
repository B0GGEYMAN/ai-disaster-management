"""SQLite store for sensor readings and issued alerts."""

import sqlite3
from pathlib import Path

import pandas as pd

MAX_ROWS = 5000

_DDL = """
CREATE TABLE IF NOT EXISTS readings (
    sensor TEXT NOT NULL, variable TEXT NOT NULL, time REAL NOT NULL, value REAL NOT NULL,
    PRIMARY KEY (sensor, variable, time)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS alerts (
    identifier TEXT PRIMARY KEY, sent TEXT NOT NULL, hazard TEXT NOT NULL,
    level INTEGER NOT NULL, headline TEXT NOT NULL, cap_xml TEXT NOT NULL
);
"""


class Store:
    """A thin wrapper; one short-lived connection per call keeps it thread-safe."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._connect() as db:
            db.executescript(_DDL)
        db.close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def _write(self, sql: str, rows) -> None:
        db = self._connect()
        try:
            with db:
                db.executemany(sql, rows)
        finally:
            db.close()

    def _read(self, sql: str, args=()) -> list[dict]:
        db = self._connect()
        try:
            return [dict(r) for r in db.execute(sql, args)]
        finally:
            db.close()

    def insert(self, readings) -> None:
        """Insert readings; an existing (sensor, variable, time) is left unchanged."""
        self._write("INSERT OR IGNORE INTO readings VALUES (?, ?, ?, ?)",
                    [(r.sensor, r.variable, r.time, r.value) for r in readings])

    def latest(self, sensor: str, variable: str, limit: int = 240) -> list[dict]:
        """Most recent ``limit`` readings (capped at MAX_ROWS), oldest first."""
        limit = max(1, min(int(limit), MAX_ROWS))
        rows = self._read(
            "SELECT time, value FROM readings WHERE sensor = ? AND variable = ? "
            "ORDER BY time DESC LIMIT ?", (sensor, variable, limit))
        return rows[::-1]

    def series(self, sensor: str, variable: str) -> pd.Series:
        """Full series indexed by UTC time (internal use by the processing layer)."""
        rows = self._read("SELECT time, value FROM readings WHERE sensor = ? AND variable = ? "
                          "ORDER BY time", (sensor, variable))
        index = pd.to_datetime([r["time"] for r in rows], unit="s", utc=True)
        return pd.Series([r["value"] for r in rows], index=index, name=variable, dtype=float)

    def count(self) -> int:
        return self._read("SELECT COUNT(*) AS n FROM readings")[0]["n"]

    def save_alert(self, identifier, sent, hazard, level, headline, cap_xml) -> None:
        self._write("INSERT OR REPLACE INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
                    [(identifier, sent, hazard, level, headline, cap_xml)])

    def alerts(self) -> list[dict]:
        return self._read("SELECT identifier, sent, hazard, level, headline FROM alerts "
                          "ORDER BY level DESC, identifier LIMIT 500")

    def alert_xml(self, identifier: str) -> str | None:
        rows = self._read("SELECT cap_xml FROM alerts WHERE identifier = ?", (identifier,))
        return rows[0]["cap_xml"] if rows else None
