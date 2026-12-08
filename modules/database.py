"""Optional SQLite storage for practice attempts and user progress (Sections 7 & 11)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class PracticeAttempt:
    id: int
    timestamp: str
    sign_id: str
    total_score: float
    landmark_score: float
    angle_score: float
    iou_score: float
    hu_score: float
    primary_feedback: str


class PracticeDatabase:
    """Lightweight local SQLite database recording practice scores over time."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS practice_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    sign_id TEXT NOT NULL,
                    total_score REAL NOT NULL,
                    landmark_score REAL NOT NULL,
                    angle_score REAL NOT NULL,
                    iou_score REAL NOT NULL,
                    hu_score REAL NOT NULL,
                    primary_feedback TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_attempt(
        self,
        sign_id: str,
        total_score: float,
        landmark_score: float,
        angle_score: float,
        iou_score: float,
        hu_score: float,
        primary_feedback: str,
    ) -> int:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO practice_attempts
                    (timestamp, sign_id, total_score, landmark_score, angle_score, iou_score, hu_score, primary_feedback)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, sign_id, total_score, landmark_score, angle_score, iou_score, hu_score, primary_feedback),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_recent_attempts(self, limit: int = 30, sign_id: Optional[str] = None) -> List[PracticeAttempt]:
        with self._connect() as conn:
            if sign_id:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, sign_id, total_score, landmark_score, angle_score, iou_score, hu_score, primary_feedback
                    FROM practice_attempts
                    WHERE sign_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (sign_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, sign_id, total_score, landmark_score, angle_score, iou_score, hu_score, primary_feedback
                    FROM practice_attempts
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [PracticeAttempt(*row) for row in rows]

    def get_summary_by_sign(self) -> List[Dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT sign_id, COUNT(*) as attempts, AVG(total_score) as avg_score, MAX(total_score) as best_score
                FROM practice_attempts
                GROUP BY sign_id
                ORDER BY sign_id ASC
                """
            ).fetchall()
        return [
            {
                "sign_id": row[0],
                "attempts": int(row[1]),
                "avg_score": float(row[2]),
                "best_score": float(row[3]),
            }
            for row in rows
        ]
