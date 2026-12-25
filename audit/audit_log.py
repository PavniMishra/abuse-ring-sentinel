"""SQLite audit store with per-request connections and append-only application semantics."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3
from uuid import uuid4

SCHEMA = """CREATE TABLE IF NOT EXISTS decisions (
 id TEXT PRIMARY KEY, created_at TEXT NOT NULL, account_id TEXT NOT NULL,
 model_version TEXT NOT NULL, score REAL NOT NULL, threshold REAL NOT NULL,
 verdict TEXT NOT NULL, evidence_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_account_created ON decisions(account_id, created_at DESC);
CREATE INDEX IF NOT EXISTS decisions_created ON decisions(created_at DESC);"""

class AuditStore:
    def __init__(self, path):
        self.path=path
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
    @contextmanager
    def _connect(self):
        conn=sqlite3.connect(str(self.path),timeout=10)
        conn.row_factory=sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()
    def append(self, result):
        event={"id":str(uuid4()),"created_at":datetime.now(timezone.utc).isoformat(),
               "account_id":result["account_id"],"model_version":result["model_version"],
               "score":result["risk_score"],"threshold":result["threshold"],"verdict":result["verdict"]}
        with self._connect() as conn:
            conn.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?)",
                tuple(event.values())+(json.dumps({"features":result["features"],
                    "explanation":result["explanation"]},allow_nan=False),))
        return event
    def recent(self,limit=20,account_id=None):
        with self._connect() as conn:
            if account_id:
                rows=conn.execute("SELECT * FROM decisions WHERE account_id=? ORDER BY created_at DESC LIMIT ?",
                                  (account_id,limit)).fetchall()
            else:
                rows=conn.execute("SELECT * FROM decisions ORDER BY created_at DESC LIMIT ?",(limit,)).fetchall()
        return [{**{k:r[k] for k in r.keys() if k!="evidence_json"},"evidence":json.loads(r["evidence_json"])} for r in rows]
