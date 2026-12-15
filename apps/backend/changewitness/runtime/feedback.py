"""
feedback.py - 👍 / 👎 on a task, and the 👎 ones exported as regression-case candidates

A thumbs-down is not a test case yet: it says "this answer was bad", not what the right answer is.
The export carries the question, the answer and its checked evidence so a person can write the expected result;
only then does it join the eval set (the graders need ground truth).
"""

import sqlite3
import threading
import time
from pathlib import Path
from typing import Literal

Rating = Literal["up", "down"]


class FeedbackStore:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS feedback (task_id TEXT PRIMARY KEY, owner TEXT, rating TEXT,"
                " comment TEXT, ts REAL)"
            )

    def set(
        self, task_id: str, owner: str, rating: Rating, comment: str | None
    ) -> dict:
        """One rating per task; rating again replaces it (changing your mind is normal)."""
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO feedback VALUES (?, ?, ?, ?, ?) ON CONFLICT(task_id) DO UPDATE SET"
                " rating = excluded.rating, comment = excluded.comment, ts = excluded.ts",
                (task_id, owner, rating, comment, time.time()),
            )
        return self.get(task_id)

    def get(self, task_id: str) -> dict | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT task_id, rating, comment, ts FROM feedback WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return dict(zip(("task_id", "rating", "comment", "ts"), row)) if row else None

    def down(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT task_id, owner, comment, ts FROM feedback WHERE rating = 'down' ORDER BY ts"
            ).fetchall()
        return [dict(zip(("task_id", "owner", "comment", "ts"), r)) for r in rows]


def regression_candidate(task: dict, feedback: dict, result_event: dict | None) -> dict:
    evidence = (result_event or {}).get("evidence", [])
    return {
        "id": f"feedback:{task['id']}",
        "source": "user_feedback",
        "repo_id": task["repo_id"],
        "question": task["question"],
        "answer_then": (result_event or {}).get("answer", ""),
        "user_comment": feedback.get("comment"),
        "evidence_then": [
            {
                k: r.get(k)
                for k in ("claim", "evidence", "confidence", "location_status")
            }
            for r in evidence
        ],
        "suspect_rows": sum(
            1
            for r in evidence
            if r.get("confidence") == "confirmed"
            and r.get("location_status") in ("line", "missing")
        ),
        "expected": None,  # to be written by a person before this becomes an eval case
    }
