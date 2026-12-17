"""Unit and integration tests for Pine-to-Python parity and FastAPI webhook bridge."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.generate_report import generate_parity_report
from src.parity_validator import (
    SYNTHETIC_LABEL,
    compare_tv_vs_python,
    compute_tv_atr,
    compute_tv_ema,
    compute_wilder_rma,
    generate_synthetic_ohlcv,
    run_parity_validation,
    run_python_strategy,
)
from src.webhook_bridge import PAPER_ONLY, create_app, run_webhook_simulation


def test_pine_script_contains_strategy_rules_and_json_payload() -> None:
    pine_path = Path("pine/donchian_ema_strategy.pine")
    assert pine_path.exists()
    pine_src = pine_path.read_text(encoding="utf-8")
    assert "//@version=5" in pine_src
    assert "ta.highest(high[1]" in pine_src
    assert "ta.ema(close" in pine_src
    assert "ta.atr(" in pine_src
    assert "process_orders_on_close=false" in pine_src
    assert '"paper_only":true' in pine_src


def test_tv_ema_and_wilder_rma_exact_math() -> None:
    s = pd.Series([10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
    ema = compute_tv_ema(s, length=3)
    assert np.isnan(ema.iloc[0]) and np.isnan(ema.iloc[1])
    # First seed = mean(10, 12, 14) = 12.0; alpha = 2/(3+1) = 0.5 -> next = 0.5*16 + 0.5*12 = 14.0
    np.testing.assert_allclose(ema.iloc[2], 12.0, atol=1e-12)
    np.testing.assert_allclose(ema.iloc[3], 14.0, atol=1e-12)

    rma = compute_wilder_rma(s, length=3)
    # First seed = 12.0; next = (16 + 2*12)/3 = 40/3
    np.testing.assert_allclose(rma.iloc[2], 12.0, atol=1e-12)
    np.testing.assert_allclose(rma.iloc[3], 40.0 / 3.0, atol=1e-12)


def test_causal_next_open_execution_no_lookahead() -> None:
    ohlcv = generate_synthetic_ohlcv(n_bars=250, seed=42)
    trades_full, _ = run_python_strategy(ohlcv)
    if trades_full.empty:
        pytest.skip("No trades triggered in first 250 bars")

    first_trade = trades_full.iloc[0]
    eb = int(first_trade["entry_bar"])
    # Entry must fill strictly at open[eb] and truncating bars after eb + 1 must not alter entry
    np.testing.assert_allclose(first_trade["entry_price"], ohlcv["open"].iloc[eb], atol=1e-12)
    trades_trunc, _ = run_python_strategy(ohlcv.iloc[: eb + 2].reset_index(drop=True))
    if not trades_trunc.empty:
        assert int(trades_trunc.iloc[0]["entry_bar"]) == eb
        np.testing.assert_allclose(
            trades_trunc.iloc[0]["entry_price"], first_trade["entry_price"], atol=1e-12
        )


def test_pine_vs_python_full_parity_validation(tmp_path: Path) -> None:
    res = run_parity_validation(data_dir=tmp_path, seed=42)
    assert res["parity_passed"] is True
    assert res["tv_trade_count"] >= 10
    assert res["tv_trade_count"] == res["py_trade_count"]
    assert res["timestamp_match_pct"] == 100.0
    assert res["signal_reason_match_pct"] == 100.0
    assert res["max_price_diff_bps"] < 1.0
    assert res["max_equity_residual_bps"] < 5.0


def test_parity_validator_detects_injected_mismatch(tmp_path: Path) -> None:
    res = run_parity_validation(data_dir=tmp_path, seed=42)
    tv_trades = pd.read_csv(res["tv_csv_path"])
    bad_py = res["py_trades"].copy()
    bad_py.loc[0, "entry_price"] = bad_py.loc[0, "entry_price"] * 1.01  # +100 bps mismatch

    eq = res["equity_overlay_df"]
    tv_eq = pd.DataFrame({"timestamp": eq["timestamp"], "equity_usd": eq["tv_equity_usd"]})
    py_eq = pd.DataFrame({"timestamp": eq["timestamp"], "equity_usd": eq["py_equity_usd"]})

    bad_check = compare_tv_vs_python(tv_trades, bad_py, tv_eq, py_eq, max_bps_tolerance=5.0)
    assert bad_check["parity_passed"] is False
    assert bad_check["max_price_diff_bps"] > 90.0


def test_webhook_health_and_wal_mode(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "events.sqlite3", shared_secret="UNIT_SECRET")
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["paper_only"] is True
    assert body["journal_mode"] == "wal"


def _sample_payload(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "event_id": "SYNTH_PERP_4H_BUY_101",
        "strategy": "DC20_EMA50_DEMO",
        "symbol": "SYNTH_PERP",
        "timeframe": "4H",
        "action": "buy",
        "price": 1052.75,
        "qty": 94.9893,
        "bar_time": "2025-03-10T08:00:00Z",
        "paper_only": True,
    }
    base.update(overrides)
    return base


def test_webhook_accepts_valid_payload_and_formats_telegram(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "events.sqlite3", shared_secret="UNIT_SECRET")
    client = TestClient(app)
    resp = client.post(
        "/webhook/tradingview",
        json=_sample_payload(),
        headers={"X-Webhook-Secret": "UNIT_SECRET"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ACCEPTED"
    assert data["deduplicated"] is False
    assert data["paper_only"] is True
    assert "[PAPER_ONLY | NO LIVE ORDERS]" in data["telegram_preview"]
    assert "BUY SYNTH_PERP (4H)" in data["telegram_preview"]


def test_webhook_rejects_duplicate_event_id(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "events.sqlite3", shared_secret="UNIT_SECRET")
    client = TestClient(app)
    headers = {"X-Webhook-Secret": "UNIT_SECRET"}
    payload = _sample_payload(event_id="DUP_EVT_001")

    r1 = client.post("/webhook/tradingview", json=payload, headers=headers)
    r2 = client.post("/webhook/tradingview", json=payload, headers=headers)
    assert r1.status_code == 200 and r1.json()["deduplicated"] is False
    assert r2.status_code == 200 and r2.json()["status"] == "DUPLICATE_IGNORED"
    assert r2.json()["deduplicated"] is True
    assert app.state.store.get_event_count() == 1


def test_webhook_rejects_invalid_and_missing_secret(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "events.sqlite3", shared_secret="UNIT_SECRET")
    client = TestClient(app)
    r_missing = client.post("/webhook/tradingview", json=_sample_payload())
    r_wrong = client.post(
        "/webhook/tradingview",
        json=_sample_payload(),
        headers={"X-Webhook-Secret": "WRONG"},
    )
    assert r_missing.status_code == 401
    assert r_wrong.status_code == 401
    assert app.state.store.get_event_count() == 0


def test_webhook_enforces_paper_only_lock(tmp_path: Path) -> None:
    assert PAPER_ONLY is True
    app = create_app(db_path=tmp_path / "events.sqlite3", shared_secret="UNIT_SECRET")
    client = TestClient(app)
    resp = client.post(
        "/webhook/tradingview",
        json=_sample_payload(paper_only=False),
        headers={"X-Webhook-Secret": "UNIT_SECRET"},
    )
    assert resp.status_code == 403
    assert resp.json()["status"] == "REJECTED_PAPER_LOCK"
    assert app.state.store.get_event_count() == 0


def test_webhook_validates_json_schema(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "events.sqlite3", shared_secret="UNIT_SECRET")
    client = TestClient(app)
    headers = {"X-Webhook-Secret": "UNIT_SECRET"}

    r_bad_price = client.post(
        "/webhook/tradingview",
        json=_sample_payload(price=-10.0),
        headers=headers,
    )
    r_extra_field = client.post(
        "/webhook/tradingview",
        json=_sample_payload(unexpected="field"),
        headers=headers,
    )
    assert r_bad_price.status_code == 422
    assert r_extra_field.status_code == 422
    audit = app.state.store.get_audit_log()
    assert (audit["outcome"] == "REJECTED_SCHEMA").sum() == 2


def test_webhook_simulation_records_all_outcome_categories(tmp_path: Path) -> None:
    ohlcv = generate_synthetic_ohlcv(n_bars=1000, seed=42)
    trades, _ = run_python_strategy(ohlcv)
    sim = run_webhook_simulation(trades, db_path=tmp_path / "sim.sqlite3")
    counts = sim["outcome_counts"]
    assert counts["ACCEPTED"] == len(trades) * 2
    assert counts["DUPLICATE"] == 6
    assert counts["REJECTED_AUTH"] == 3
    assert counts["REJECTED_PAPER_LOCK"] == 2
    assert counts["REJECTED_SCHEMA"] == 2
    assert sim["journal_mode"] == "wal"


def test_end_to_end_report_and_figures_public_safe(tmp_path: Path) -> None:
    out = generate_parity_report(
        data_dir=tmp_path / "data",
        report_path=tmp_path / "reports" / "parity_audit_summary.md",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
    )
    assert out["parity"]["parity_passed"] is True
    rep_path = Path(out["report_path"])
    assert rep_path.exists()
    rep_text = rep_path.read_text(encoding="utf-8")

    assert SYNTHETIC_LABEL in rep_text
    assert "PAPER_ONLY = True" in rep_text
    assert "figures/equity_parity_overlay.png" in rep_text
    assert "figures/trade_timestamp_alignment.png" in rep_text
    assert "figures/webhook_latency_and_dedup.png" in rep_text
    assert "C:\\Users" not in rep_text
    assert "/Users/" not in rep_text
    assert (os.environ.get("USER") or os.environ.get("USERNAME") or "") not in rep_text

    for fig_p in out["figures"]:
        p = Path(fig_p)
        assert p.exists()
        assert p.stat().st_size > 10_000
