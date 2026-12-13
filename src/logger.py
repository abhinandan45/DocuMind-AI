import sqlite3

DB = "logs.db"


def _conn():
    c = sqlite3.connect(DB)
    c.execute(
        """CREATE TABLE IF NOT EXISTS queries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT, question TEXT, answer TEXT,
            blocked INTEGER, rewrites INTEGER, seconds REAL)"""
    )
    return c


def log_query(question, answer, blocked, rewrites, seconds):
    c = _conn()
    c.execute(
        "INSERT INTO queries (ts, question, answer, blocked, rewrites, seconds) "
        "VALUES (datetime('now'), ?, ?, ?, ?, ?)",
        (question, answer, int(blocked), rewrites, seconds),
    )
    c.commit()
    c.close()


def stats():
    c = _conn()
    row = c.execute(
        "SELECT COUNT(*), COALESCE(SUM(blocked), 0), "
        "COALESCE(AVG(seconds), 0), COALESCE(AVG(rewrites), 0) FROM queries"
    ).fetchone()
    c.close()
    return {"total": row[0], "blocked": row[1], "avg_seconds": row[2], "avg_rewrites": row[3]}