"""Persistent reservations: uncertain/cancelled requests retain their worst-case allowance."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager

import psutil

from .embedding import ModelUnavailable
from .store import now


class TokenBudget:
    def __init__(self, path, campaign, caps):
        self.path, self.campaign, self.caps = path, campaign, caps
        with self.connect() as db:
            db.executescript("""CREATE TABLE IF NOT EXISTS campaigns(id TEXT PRIMARY KEY,spec TEXT);
              CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY,campaign TEXT,pid INTEGER,
              active INTEGER,input_reserved INTEGER,output_reserved INTEGER,cost_reserved REAL,
              event TEXT,started_at TEXT);""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _totals(self, db):
        rows = db.execute(
            "SELECT input_reserved,output_reserved,cost_reserved,event FROM requests WHERE campaign=?",
            (self.campaign,),
        ).fetchall()
        totals = {
            "requests": len(rows),
            "input_tokens_charged_to_cap": 0,
            "output_tokens_charged_to_cap": 0,
            "cost_charged_to_cap": 0.0,
            "unknown_usage_requests": 0,
        }
        for inp, out, cost, event in rows:
            e = json.loads(event) if event else {}
            known = e.get("input_tokens") is not None and e.get("output_tokens") is not None
            totals["input_tokens_charged_to_cap"] += e["input_tokens"] if known else inp
            totals["output_tokens_charged_to_cap"] += e["output_tokens"] if known else out
            totals["cost_charged_to_cap"] += (
                e["estimated_cost"] if known and e.get("estimated_cost") is not None else cost
            )
            totals["unknown_usage_requests"] += not known
        return totals

    def status(self):
        with self.connect() as db:
            totals = self._totals(db)
        return {
            "id": self.campaign,
            "caps": self.caps,
            **totals,
            "remaining_requests": max(0, self.caps["requests"] - totals["requests"]),
        }

    def reserve(self, inp, out, cost):
        if any(v < 0 for v in (inp, out, cost)):
            raise ValueError("预算预留值不能为负")
        token = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            encoded = json.dumps(self.caps, sort_keys=True)
            db.execute("INSERT OR IGNORE INTO campaigns VALUES (?,?)", (self.campaign, encoded))
            if db.execute("SELECT spec FROM campaigns WHERE id=?", (self.campaign,)).fetchone()[0] != encoded:
                raise ModelUnavailable("预算 ID 的配置已固定；更改限额需要新的明确授权")
            active = db.execute(
                "SELECT pid FROM requests WHERE campaign=? AND active=1", (self.campaign,)
            ).fetchall()
            if any(psutil.pid_exists(pid) for (pid,) in active):
                raise ModelUnavailable("试点最大并发为 1，已有请求正在执行")
            totals = self._totals(db)
            if (
                totals["requests"] >= self.caps["requests"]
                or totals["input_tokens_charged_to_cap"] + inp > self.caps["input_tokens"]
                or totals["output_tokens_charged_to_cap"] + out > self.caps["output_tokens"]
                or totals["cost_charged_to_cap"] + cost > self.caps["cost"] + 1e-12
            ):
                raise ModelUnavailable("持久化请求 / token / 金额预算不足，已停止；重启不会重置")
            db.execute(
                "INSERT INTO requests VALUES (?,?,?,1,?,?,?,NULL,?)",
                (token, self.campaign, os.getpid(), inp, out, cost, now()),
            )
        return token

    def finish(self, token, event):
        with self.connect() as db:
            db.execute(
                "UPDATE requests SET active=0,event=? WHERE id=? AND campaign=?",
                (json.dumps(event, ensure_ascii=False), token, self.campaign),
            )

    def events(self):
        with self.connect() as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT event FROM requests WHERE campaign=? AND event IS NOT NULL ORDER BY rowid",
                    (self.campaign,),
                )
            ]
