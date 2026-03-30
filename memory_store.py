"""SQLite-backed memory and rate-limiting utilities."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from models import ConversationMessage


class RateLimitExceededError(RuntimeError):
    """Raised when a session exceeds the configured rate limit."""


class MemoryStore:
    """Persistent SQLite storage for sessions, messages, and escalation state."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _initialize(self) -> None:
        """Create the required tables and indexes."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    escalated INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_session_timestamp
                ON messages(session_id, timestamp)
                """
            )

    def ensure_session(self, session_id: str) -> None:
        """Create the session if it does not already exist."""
        now = self._utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO sessions(session_id, escalated, created_at, updated_at)
                VALUES(?, 0, ?, ?)
                ON CONFLICT(session_id) DO NOTHING
                """,
                (session_id, now, now),
            )

    def append_message(self, session_id: str, role: str, message: str) -> None:
        """Persist a conversation message for a session."""
        self.ensure_session(session_id)
        now = self._utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages(session_id, role, message, timestamp)
                VALUES(?, ?, ?, ?)
                """,
                (session_id, role, message, now),
            )
            connection.execute(
                """
                UPDATE sessions
                SET updated_at = ?
                WHERE session_id = ?
                """,
                (now, session_id),
            )

    def get_recent_messages(
        self,
        session_id: str,
        limit: int,
    ) -> list[ConversationMessage]:
        """Return the most recent messages for the session."""
        self.ensure_session(session_id)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, message, timestamp
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [
            ConversationMessage(
                role=row["role"],
                message=row["message"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
            )
            for row in reversed(rows)
        ]

    def get_user_messages(self, session_id: str) -> list[str]:
        """Return all user-authored messages in the session."""
        self.ensure_session(session_id)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT message
                FROM messages
                WHERE session_id = ? AND role = 'user'
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [str(row["message"]) for row in rows]

    def enforce_rate_limit(
        self,
        session_id: str,
        max_messages: int,
        window_seconds: int,
    ) -> None:
        """Raise if the session exceeded the configured per-minute limit."""
        self.ensure_session(session_id)
        cutoff = (
            datetime.now(timezone.utc) - timedelta(seconds=window_seconds)
        ).isoformat()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS message_count
                FROM messages
                WHERE session_id = ?
                  AND role = 'user'
                  AND timestamp >= ?
                """,
                (session_id, cutoff),
            ).fetchone()
        if row and int(row["message_count"]) >= max_messages:
            raise RateLimitExceededError(
                "Rate limit exceeded. Please wait before sending another message."
            )

    def is_escalated(self, session_id: str) -> bool:
        """Return whether the session is currently escalated."""
        self.ensure_session(session_id)
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT escalated
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return bool(row["escalated"]) if row else False

    def set_escalated(self, session_id: str, value: bool = True) -> None:
        """Set the escalation state for a session."""
        self.ensure_session(session_id)
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE sessions
                SET escalated = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (1 if value else 0, self._utc_now(), session_id),
            )

    def _utc_now(self) -> str:
        """Return the current UTC time in ISO-8601 form."""
        return datetime.now(timezone.utc).isoformat()
