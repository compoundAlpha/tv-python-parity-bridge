"""FastAPI TradingView webhook receiver with PAPER_ONLY lock, WAL dedup, and Telegram preview."""

from __future__ import annotations

import hmac
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

import pandas as pd
from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, field_validator

PAPER_ONLY: Final[bool] = True
DEFAULT_DEMO_SECRET: Final[str] = "DEMO_SHARED_SECRET_LOCAL"


class TradingViewWebhookPayload(BaseModel):
    """Strict schema for TradingView JSON webhook alerts (PAPER_ONLY = True)."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., min_length=3, max_length=128)
    strategy: str = Field(..., min_length=1, max_length=64)
    symbol: str = Field(..., min_length=1, max_length=32)
    timeframe: str = Field(..., min_length=1, max_length=16)
    action: Literal["buy", "sell", "exit"]
    price: float = Field(..., gt=0.0)
    qty: float = Field(..., gt=0.0)
    bar_time: str = Field(..., min_length=10, max_length=64)
    paper_only: bool = True

    @field_validator("action", mode="before")
    @classmethod
    def _normalize_action(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        raise ValueError("action must be a string ('buy', 'sell', or 'exit')")

    @field_validator("bar_time")
    @classmethod
    def _validate_iso_bar_time(cls, value: str) -> str:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("bar_time must include a timezone offset or 'Z'")
        return value


def format_telegram_preview(payload: TradingViewWebhookPayload) -> str:
    """Format a safe, non-transactional Telegram alert preview string."""
    notional = payload.price * payload.qty
    return (
        f"[PAPER_ONLY | NO LIVE ORDERS]\n"
        f"Strategy : {payload.strategy}\n"
        f"Signal   : {payload.action.upper()} {payload.symbol} ({payload.timeframe})\n"
        f"Price    : ${payload.price:,.2f} | Qty: {payload.qty:.4f} (~${notional:,.2f})\n"
        f"Bar Time : {payload.bar_time}\n"
        f"Event ID : {payload.event_id}"
    )


class WebhookEventStore:
    """WAL-mode SQLite deduplicated webhook store & latency audit log."""

    def __init__(self, db_path: Path | str = Path("data/webhook_events.sqlite3")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS webhook_events (
                        event_id TEXT PRIMARY KEY,
                        strategy TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        action TEXT NOT NULL,
                        price REAL NOT NULL,
                        qty REAL NOT NULL,
                        bar_time TEXT NOT NULL,
                        paper_only INTEGER NOT NULL CHECK (paper_only = 1),
                        telegram_preview TEXT NOT NULL,
                        received_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS webhook_audit_log (
                        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_id TEXT,
                        outcome TEXT NOT NULL,
                        http_status INTEGER NOT NULL,
                        latency_ms REAL NOT NULL,
                        detail TEXT NOT NULL,
                        logged_utc TEXT NOT NULL
                    );
                    """
                )

    def get_journal_mode(self) -> str:
        with closing(self._connect()) as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            return str(mode).lower()

    def insert_event_if_new(
        self, payload: TradingViewWebhookPayload, telegram_preview: str
    ) -> bool:
        """Insert event atomically if event_id is unseen; return False on duplicate."""
        now_utc = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO webhook_events (
                        event_id, strategy, symbol, timeframe, action,
                        price, qty, bar_time, paper_only, telegram_preview, received_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?);
                    """,
                    (
                        payload.event_id,
                        payload.strategy,
                        payload.symbol,
                        payload.timeframe,
                        payload.action,
                        float(payload.price),
                        float(payload.qty),
                        payload.bar_time,
                        telegram_preview,
                        now_utc,
                    ),
                )
                return cur.rowcount == 1

    def log_audit(
        self,
        event_id: str | None,
        outcome: str,
        http_status: int,
        latency_ms: float,
        detail: str,
    ) -> None:
        now_utc = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO webhook_audit_log (
                        event_id, outcome, http_status, latency_ms, detail, logged_utc
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (event_id, outcome, int(http_status), float(latency_ms), detail, now_utc),
                )

    def get_audit_log(self) -> pd.DataFrame:
        with closing(self._connect()) as conn:
            return pd.read_sql_query(
                "SELECT log_id, event_id, outcome, http_status, latency_ms, detail, logged_utc "
                "FROM webhook_audit_log ORDER BY log_id ASC;",
                conn,
            )

    def get_event_count(self) -> int:
        with closing(self._connect()) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM webhook_events;").fetchone()[0]
            return int(cnt)


def create_app(
    db_path: Path | str = Path("data/webhook_events.sqlite3"),
    shared_secret: str | None = None,
) -> FastAPI:
    """Build the FastAPI webhook bridge app with PAPER_ONLY=True enforcement."""
    expected_secret = shared_secret or os.getenv("WEBHOOK_SHARED_SECRET", DEFAULT_DEMO_SECRET)
    store = WebhookEventStore(db_path=db_path)

    app = FastAPI(
        title="TradingView-to-Python Paper Webhook Bridge",
        version="1.0.0",
        description="PAPER_ONLY=True webhook receiver with secret auth, WAL dedup, and Telegram preview.",
    )
    app.state.store = store

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        start_ts = getattr(request.state, "start_perf", time.perf_counter())
        latency_ms = (time.perf_counter() - start_ts) * 1000.0
        store.log_audit(
            event_id=None,
            outcome="REJECTED_SCHEMA",
            http_status=422,
            latency_ms=latency_ms,
            detail="Payload failed Pydantic schema validation.",
        )
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors(), "status": "REJECTED_SCHEMA", "paper_only": PAPER_ONLY},
        )

    @app.middleware("http")
    async def _attach_timer(request: Request, call_next: Any) -> Any:
        request.state.start_perf = time.perf_counter()
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "paper_only": PAPER_ONLY,
            "journal_mode": store.get_journal_mode(),
        }

    @app.post("/webhook/tradingview")
    async def receive_tradingview_webhook(
        request: Request,
        payload: TradingViewWebhookPayload,
        x_webhook_secret: str | None = Header(default=None, alias="X-Webhook-Secret"),
    ) -> JSONResponse:
        start_ts = getattr(request.state, "start_perf", time.perf_counter())

        if x_webhook_secret is None or not hmac.compare_digest(x_webhook_secret, expected_secret):
            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            store.log_audit(
                event_id=payload.event_id,
                outcome="REJECTED_AUTH",
                http_status=401,
                latency_ms=latency_ms,
                detail="Missing or invalid X-Webhook-Secret header.",
            )
            return JSONResponse(
                status_code=401,
                content={
                    "status": "REJECTED_AUTH",
                    "detail": "Invalid or missing X-Webhook-Secret",
                    "paper_only": PAPER_ONLY,
                },
            )

        if PAPER_ONLY is not True or payload.paper_only is not True:
            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            store.log_audit(
                event_id=payload.event_id,
                outcome="REJECTED_PAPER_LOCK",
                http_status=403,
                latency_ms=latency_ms,
                detail="Live execution disabled: PAPER_ONLY=True lock enforced.",
            )
            return JSONResponse(
                status_code=403,
                content={
                    "status": "REJECTED_PAPER_LOCK",
                    "detail": "PAPER_ONLY=True is hard-locked; non-paper payloads are blocked.",
                    "paper_only": PAPER_ONLY,
                },
            )

        preview = format_telegram_preview(payload)
        inserted = store.insert_event_if_new(payload, preview)
        latency_ms = (time.perf_counter() - start_ts) * 1000.0

        if not inserted:
            store.log_audit(
                event_id=payload.event_id,
                outcome="DUPLICATE",
                http_status=200,
                latency_ms=latency_ms,
                detail="Duplicate event_id safely ignored.",
            )
            return JSONResponse(
                status_code=200,
                content={
                    "status": "DUPLICATE_IGNORED",
                    "deduplicated": True,
                    "paper_only": PAPER_ONLY,
                    "event_id": payload.event_id,
                },
            )

        store.log_audit(
            event_id=payload.event_id,
            outcome="ACCEPTED",
            http_status=200,
            latency_ms=latency_ms,
            detail="New paper alert accepted and Telegram preview formatted.",
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ACCEPTED",
                "deduplicated": False,
                "paper_only": PAPER_ONLY,
                "event_id": payload.event_id,
                "telegram_preview": preview,
            },
        )

    return app


def run_webhook_simulation(
    trades_df: pd.DataFrame,
    db_path: Path | str = Path("data/webhook_events.sqlite3"),
) -> dict[str, Any]:
    """Replay trade entry/exit alerts, duplicate retries, and security rejections via TestClient."""
    db_file = Path(db_path)
    if db_file.exists():
        db_file.unlink()

    demo_secret = "SIM_TEST_SECRET_DO_NOT_USE_PROD"
    app = create_app(db_path=db_file, shared_secret=demo_secret)
    client = TestClient(app)

    sample_preview = ""
    headers = {"X-Webhook-Secret": demo_secret}

    alert_payloads: list[dict[str, Any]] = []
    for _, row in trades_df.iterrows():
        tid = int(row["trade_id"])
        sym = str(row["symbol"])
        qty = round(float(row["qty"]), 4)
        entry_ts = pd.to_datetime(row["entry_time"], utc=True).isoformat().replace("+00:00", "Z")
        exit_ts = pd.to_datetime(row["exit_time"], utc=True).isoformat().replace("+00:00", "Z")

        alert_payloads.append(
            {
                "event_id": f"{sym}_4H_BUY_T{tid:03d}",
                "strategy": "DC20_EMA50_DEMO",
                "symbol": sym,
                "timeframe": "4H",
                "action": "buy",
                "price": round(float(row["entry_price"]), 2),
                "qty": qty,
                "bar_time": entry_ts,
                "paper_only": True,
            }
        )
        alert_payloads.append(
            {
                "event_id": f"{sym}_4H_EXIT_T{tid:03d}",
                "strategy": "DC20_EMA50_DEMO",
                "symbol": sym,
                "timeframe": "4H",
                "action": "exit",
                "price": round(float(row["exit_price"]), 2),
                "qty": qty,
                "bar_time": exit_ts,
                "paper_only": True,
            }
        )

    # Send valid alerts
    for idx, payload in enumerate(alert_payloads):
        resp = client.post("/webhook/tradingview", json=payload, headers=headers)
        if idx == 0 and resp.status_code == 200:
            sample_preview = str(resp.json().get("telegram_preview", ""))

    # Replay first 6 alerts as duplicate retries
    for payload in alert_payloads[:6]:
        client.post("/webhook/tradingview", json=payload, headers=headers)

    # Probe invalid secret rejections (3 probes)
    for idx in range(3):
        client.post(
            "/webhook/tradingview",
            json={**alert_payloads[0], "event_id": f"BAD_AUTH_{idx}"},
            headers={"X-Webhook-Secret": "WRONG_SECRET"},
        )

    # Probe PAPER_ONLY=False lock enforcement (2 probes)
    for idx in range(2):
        client.post(
            "/webhook/tradingview",
            json={**alert_payloads[0], "event_id": f"LIVE_BLOCK_{idx}", "paper_only": False},
            headers=headers,
        )

    # Probe invalid JSON schema rejections (2 probes)
    client.post(
        "/webhook/tradingview",
        json={"event_id": "BAD_SCHEMA_1", "action": "buy", "price": -5.0},
        headers=headers,
    )
    client.post(
        "/webhook/tradingview",
        json={"event_id": "BAD_SCHEMA_2", "strategy": "X", "symbol": "Y", "timeframe": "4H", "action": "short_invalid", "price": 100.0, "qty": 1.0, "bar_time": "2025-01-01T00:00:00Z"},
        headers=headers,
    )

    store: WebhookEventStore = app.state.store
    audit_df = store.get_audit_log()
    outcome_counts = audit_df["outcome"].value_counts().to_dict()

    return {
        "audit_df": audit_df,
        "outcome_counts": outcome_counts,
        "unique_events": store.get_event_count(),
        "journal_mode": store.get_journal_mode(),
        "sample_telegram_preview": sample_preview,
    }
