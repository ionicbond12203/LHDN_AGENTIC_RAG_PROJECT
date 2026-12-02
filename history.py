"""Persist completed conversations for the local Streamlit demo."""

import json
import sqlite3
from contextlib import closing, contextmanager
from typing import NotRequired

from config import ROOT, Answer, Corpus

HISTORY_DB = ROOT / "data/chat_history.sqlite3"


class Turn(Answer):
    question: str
    strategy: str
    corpus: NotRequired[Corpus]


@contextmanager
def _database():
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(HISTORY_DB)) as database, database:
        database.execute("PRAGMA foreign_keys = ON")
        database.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL
            )
        """)
        database.execute("""
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id),
                payload TEXT NOT NULL
            )
        """)
        database.execute("CREATE INDEX IF NOT EXISTS turns_by_conversation ON turns (conversation_id, id)")
        yield database


def read_history(conversation_id: str | None) -> tuple[list[tuple[str, str]], list[Turn]]:
    with _database() as database:
        conversations = database.execute("""
            SELECT conversations.id, conversations.title
            FROM conversations JOIN turns ON turns.conversation_id = conversations.id
            GROUP BY conversations.id, conversations.title
            ORDER BY MAX(turns.id) DESC
        """).fetchall()
        turns = database.execute(
            "SELECT payload FROM turns WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
        return conversations, [json.loads(payload) for (payload,) in turns]


def delete_conversation(conversation_id: str) -> None:
    with _database() as database:
        database.execute("DELETE FROM turns WHERE conversation_id = ?", (conversation_id,))
        database.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def save_turns(conversation_id: str, turns: list[Turn], *, create: bool = True) -> None:
    """Append a completed turn or import the previous in-memory transcript atomically."""
    title = " ".join(turns[0]["question"].split())
    if len(title) > 64:
        title = title[:63].rstrip() + "…"
    with _database() as database:
        if create:
            database.execute(
                "INSERT INTO conversations (id, title) VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                (conversation_id, title),
            )
        database.executemany(
            "INSERT INTO turns (conversation_id, payload) VALUES (?, ?)",
            ((conversation_id, json.dumps(turn, ensure_ascii=False)) for turn in turns),
        )
