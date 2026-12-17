# TradingView Pine-to-Python Parity & Webhook Bridge Audit

> **Safety Lock:** `PAPER_ONLY = True` | **Dataset:** `SYNTHETIC_DEMO` (1,000-bar 4H OHLCV)  
> **Educational & Portfolio Notice:** All bars, trades, and Telegram alert previews are synthetic simulations with zero live broker execution.

---

## 1. Pine Script v5 vs. Python Parity Summary

- **Pine Script Reference:** `pine/donchian_ema_strategy.pine` (`Donchian 20 / Exit 10 + EMA 50 + 2.5x ATR Stop`, `process_orders_on_close=false`)
- **TradingView Export Artifact:** `data/tv_reference_trades.csv` (`0.01` mintick fill rounding)

| Parity Metric | Value |
| --- | --- |
| Overall Parity Status | `PASS` (`ALL_CHECKS_PASSED`) |
| Reference vs. Python Trade Count | `13` vs. `13` (`9` Donchian / `4` ATR Stop) |
| Entry & Exit Timestamp Match | `100.00%` (`0` bar drift) |
| Exit Reason Match | `100.00%` |
| Median Fill Price Discrepancy | `0.0204 bps` |
| Max Fill Price Discrepancy | `0.0696 bps` (Tolerance: `5.0000 bps`) |
| Max Equity Curve Residual | `0.1568 bps` |
| Final Equity (TV Ref vs. Python) | `$119,387.92` vs. `$119,389.67` |
| Max Per-Trade P&L Delta | `$0.57` |

![Equity Parity Overlay](figures/equity_parity_overlay.png)

---

## 2. Trade-by-Trade Timestamp & Price Alignment

Python replicates TradingView's **SMA-seeded EMA** (`ta.ema`), **Wilder RMA ATR** (`ta.atr`), and **strictly causal next-open execution** (`open[t+1]`), isolating the sub-basis-point fill variance strictly to TradingView's `0.01` `mintick` rounding.

![Trade Timestamp Alignment](figures/trade_timestamp_alignment.png)

---

## 3. FastAPI Webhook Bridge & WAL Deduplication Telemetry

| Webhook Audit Metric | Observed Result |
| --- | --- |
| SQLite Event Log | `data/webhook_events.sqlite3` (`journal_mode=WAL`) |
| Total Requests Processed | `39` |
| Accepted New Alerts (`200`) | `26` (`26` unique stored events) |
| Deduplicated Retries (`200`) | `6` |
| Rejected Invalid/Missing Secret (`401`) | `3` |
| Rejected `PAPER_ONLY=False` Probes (`403`) | `2` |
| Rejected Invalid JSON Schema (`422`) | `2` |
| End-to-End Latency (P50 / P95) | `6.23 ms` / `7.97 ms` |

![Webhook Latency and Deduplication](figures/webhook_latency_and_dedup.png)

### Sample Formatted Telegram Alert Preview (No Live Transmission)
```text
[PAPER_ONLY | NO LIVE ORDERS]
Strategy : DC20_EMA50_DEMO
Signal   : BUY SYNTH_PERP (4H)
Price    : $1,125.18 | Qty: 88.8305 (~$99,950.30)
Bar Time : 2025-01-12T00:00:00Z
Event ID : SYNTH_PERP_4H_BUY_T001
```

---

## 4. Limitations & Disclaimer

1. **Reference Export Model:** `data/tv_reference_trades.csv` emulates a TradingView strategy export with `0.01` tick rounding on the shared 1,000-bar synthetic OHLCV dataset (`SYNTHETIC_DEMO`). Live TradingView broker feeds may differ due to exchange-specific bar aggregation or partial fills.
2. **Webhook Dispatch:** Telegram messages are rendered into formatted previews and stored in the WAL SQLite audit log; no outbound Telegram Bot API calls or live broker orders are sent.
3. **Educational Disclaimer:** Provided strictly for quantitative engineering and automation demonstration.
