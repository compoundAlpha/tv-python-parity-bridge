# tv-python-parity-bridge

A clean, reproducible **TradingView Pine Script v5 Strategy**, **Python Parity Validator**, and **FastAPI Webhook-to-Telegram Alert Bridge** (`PAPER_ONLY = True` hard-locked) built for quantitative engineering demonstration.

> **Hard Safety Lock & Synthetic Data Notice (`PAPER_ONLY = True` | `SYNTHETIC_DEMO`):** This repository contains zero private strategies, zero live broker adapters, zero API keys, and zero personal file paths.

---

## Architecture Overview

| Component | Path | Purpose |
| --- | --- | --- |
| **Pine Script v5 Strategy** | `pine/donchian_ema_strategy.pine` | Generic `Donchian 20 / Exit 10 + 50-EMA + 2.5x ATR Stop` breakout strategy with `process_orders_on_close=false` and JSON webhook alert payloads. |
| **Parity Validator** | `src/parity_validator.py` | Generates a deterministic 1,000-bar 4H OHLCV dataset, replicates TradingView's SMA-seeded EMA, Wilder RMA ATR, and causal next-open execution in Python, and audits trade/equity parity against a tick-rounded TradingView export CSV. |
| **FastAPI Webhook Bridge** | `src/webhook_bridge.py` | Receives JSON webhook payloads with `X-Webhook-Secret` header verification (`hmac.compare_digest`), Pydantic schema validation, `PAPER_ONLY = True` enforcement, WAL-mode SQLite `event_id` deduplication, and formatted Telegram alert previews. |
| **Report & Chart Builder** | `src/generate_report.py` | Produces `reports/parity_audit_summary.md` and 3 publication-grade 300-DPI charts in `reports/figures/`. |
| **Test Suite** | `tests/test_parity_and_webhook.py` | 13 pytest checks validating Pine/Python math & signal parity, causal execution, webhook auth, deduplication, `PAPER_ONLY` enforcement, and JSON schema checks. |
| **CI Pipeline** | `.github/workflows/ci.yml` | Runs `pytest -q` on Python `3.12` via GitHub Actions. |

---

## How Parity Testing Works

TradingView backtests often diverge from Python replications due to hidden initialization and bar-execution subtleties. `src/parity_validator.py` explicitly aligns every layer:

1. **Exact Indicator Initialization:** Implements SMA-seeded `ta.ema` (`compute_tv_ema`) and SMA-seeded Wilder `ta.rma` (`compute_wilder_rma`) matching Pine Script v5 internal recurrences.
2. **Strictly Causal Signal & Fill Timing:** Signals evaluated at bar `t` close trigger next-bar-open fills at `open[t + 1]` (`process_orders_on_close=false`), while fixed `2.5x ATR` stops are checked intrabar against `open` and `low`.
3. **Tick-Rounding Residual Isolation:** Compares TradingView's `0.01` `mintick`-rounded export (`data/tv_reference_trades.csv`) against unrounded `float64` Python execution to verify `100.0%` timestamp & exit-reason parity and `< 5.0 bps` fill/equity residual tolerance.

---

## How to Run

### 1. Setup Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Parity Validation, Webhook Simulation & Report Builder
```bash
python -m src.generate_report
```
Generates `data/synthetic_ohlcv_1000.csv`, `data/tv_reference_trades.csv`, `data/webhook_events.sqlite3` (WAL mode), [`reports/parity_audit_summary.md`](reports/parity_audit_summary.md), and the 3 charts below.

### 3. Run the FastAPI Webhook Receiver Locally (Optional)
```bash
uvicorn src.webhook_bridge:create_app --factory --host 127.0.0.1 --port 8000
```
Set `WEBHOOK_SHARED_SECRET` in your local environment before sending test requests with header `X-Webhook-Secret`.

### 4. Run Unit & Integration Tests
```bash
pytest -q
```

---

## Generated Audit Charts

| Chart | Description |
| --- | --- |
| ![Equity Parity Overlay](reports/figures/equity_parity_overlay.png) | **TradingView vs. Python Equity Parity Overlay** — Overlaid 1,000-bar equity curves and bar-by-bar basis-point residual bounded inside `+/- 5.0 bps`. |
| ![Trade Timestamp Alignment](reports/figures/trade_timestamp_alignment.png) | **Trade Timestamp & Fill Alignment** — Per-trade entry/exit price discrepancy (`bps`) and distribution confirming `0`-bar timestamp drift. |
| ![Webhook Latency and Deduplication](reports/figures/webhook_latency_and_dedup.png) | **Webhook Pipeline Outcomes & Latency** — Breakdown of accepted, deduplicated, and rejected (`401` / `403` / `422`) alerts alongside P50/P95 request latency. |

---

## Limitations & Disclaimer

- **Limitations:** Reference TradingView exports are simulated using `0.01` `mintick` rounding on a synthetic 1,000-bar OHLCV dataset (`SYNTHETIC_DEMO`). Real exchange executions can experience slippage, partial fills, and network retries.
- **No Live Execution:** `PAPER_ONLY = True` is enforced at both the FastAPI validation layer and SQLite `CHECK` constraints. Telegram alerts are rendered as formatted previews without making external API calls.
- **Educational Disclaimer:** This repository is strictly for educational, research, and software engineering portfolio demonstration purposes only.
