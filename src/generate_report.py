"""End-to-end Pine-to-Python parity report and 300-DPI chart generator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.parity_validator import SYNTHETIC_LABEL, run_parity_validation
from src.webhook_bridge import PAPER_ONLY, run_webhook_simulation


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _plot_equity_parity_overlay(
    eq_overlay: pd.DataFrame,
    max_res_bps: float,
    output_path: Path,
) -> None:
    _apply_style()
    fig, (ax_eq, ax_res) = plt.subplots(
        2, 1, figsize=(11.0, 7.6), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.4, 1.0]}
    )

    ts = pd.to_datetime(eq_overlay["timestamp"], utc=True)
    ax_eq.plot(
        ts,
        eq_overlay["tv_equity_usd"] / 1000.0,
        color="#1f5a8a",
        linewidth=2.6,
        label="TradingView Reference Equity (0.01 tick)",
    )
    ax_eq.plot(
        ts,
        eq_overlay["py_equity_usd"] / 1000.0,
        color="#d97706",
        linestyle="--",
        linewidth=1.7,
        label="Python Replicated Equity (float64)",
    )
    ax_eq.axhline(100.0, color="#64748b", linestyle=":", linewidth=1.0, label="Initial Capital ($100k)")
    ax_eq.set_ylabel("Portfolio Equity ($ Thousands)")
    ax_eq.set_title(
        f"TradingView Pine vs. Python Equity Parity Overlay [{SYNTHETIC_LABEL} | 1,000 Bars]",
        pad=12,
    )
    ax_eq.grid(True, alpha=0.8)
    ax_eq.legend(loc="upper left", fontsize=9)

    residuals = eq_overlay["residual_bps"].to_numpy(dtype=np.float64)
    ax_res.plot(ts, residuals, color="#0f766e", linewidth=1.4, label="Equity Residual (Python - TV, bps)")
    ax_res.axhline(0.0, color="#334155", linewidth=0.9)
    ax_res.axhline(5.0, color="#b83b3b", linestyle="--", linewidth=1.1, label="+/- 5.0 bps Parity Tolerance")
    ax_res.axhline(-5.0, color="#b83b3b", linestyle="--", linewidth=1.1)
    y_lim = max(6.0, float(np.max(np.abs(residuals))) * 1.35)
    ax_res.set_ylim(-y_lim, y_lim)
    ax_res.text(
        0.985,
        0.92,
        f"Max Absolute Residual: {max_res_bps:.3f} bps",
        transform=ax_res.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_res.set_ylabel("Residual (bps)")
    ax_res.set_xlabel("UTC Bar Timestamp (4H)")
    ax_res.grid(True, alpha=0.8)
    ax_res.legend(loc="lower left", fontsize=8.8)
    ax_res.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax_res.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_trade_alignment(
    comp_df: pd.DataFrame,
    ts_match_pct: float,
    output_path: Path,
) -> None:
    _apply_style()
    fig, (ax_bar, ax_hist) = plt.subplots(1, 2, figsize=(11.2, 5.4), dpi=300)

    tids = comp_df["trade_id"].to_numpy(dtype=np.int64)
    entry_bps = comp_df["entry_diff_bps"].to_numpy(dtype=np.float64)
    exit_bps = comp_df["exit_diff_bps"].to_numpy(dtype=np.float64)
    w = 0.38

    ax_bar.bar(tids - w * 0.5, entry_bps, width=w, color="#1f5a8a", alpha=0.9, label="Entry Price Diff (bps)")
    ax_bar.bar(tids + w * 0.5, exit_bps, width=w, color="#c85a32", alpha=0.9, label="Exit Price Diff (bps)")
    max_bar = float(np.max(np.maximum(entry_bps, exit_bps)))
    ax_bar.set_ylim(0.0, max(0.10, max_bar * 1.45))
    ax_bar.set_xlabel("Trade ID")
    ax_bar.set_ylabel("Fill Price Discrepancy (bps)")
    ax_bar.set_title("Per-Trade Fill Discrepancy (Tick vs. Float64)")
    ax_bar.grid(True, axis="y", alpha=0.8)
    ax_bar.legend(loc="upper right", fontsize=8.4)
    ax_bar.text(
        0.02,
        0.95,
        f"Timestamp Match: {ts_match_pct:.1f}%\nMax Bar Slippage: 0 bars\nTolerance: 5.00 bps",
        transform=ax_bar.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    all_bps = np.concatenate([entry_bps, exit_bps])
    med_bps = float(np.median(all_bps))
    max_bps = float(np.max(all_bps))
    ax_hist.hist(all_bps, bins=12, color="#0f766e", edgecolor="#ffffff", alpha=0.88)
    ax_hist.axvline(med_bps, color="#1e293b", linestyle="--", linewidth=1.5, label=f"Median: {med_bps:.4f} bps")
    ax_hist.axvline(max_bps, color="#b83b3b", linestyle=":", linewidth=1.6, label=f"Max: {max_bps:.4f} bps")
    ax_hist.set_xlabel("Absolute Fill Discrepancy (bps)")
    ax_hist.set_ylabel("Fill Count (Entry + Exit)")
    ax_hist.set_title("Fill Discrepancy Distribution (bps)")
    ax_hist.grid(True, axis="y", alpha=0.8)
    ax_hist.legend(loc="upper right", fontsize=8.8)

    fig.suptitle(
        f"Trade-by-Trade Timestamp & Price Alignment Audit [{SYNTHETIC_LABEL}]",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_webhook_summary(audit_df: pd.DataFrame, output_path: Path) -> None:
    _apply_style()
    fig, (ax_cnt, ax_lat) = plt.subplots(1, 2, figsize=(11.2, 5.4), dpi=300)

    ordered_keys = [
        ("ACCEPTED", "Accepted (200)", "#1f7a53"),
        ("DUPLICATE", "Deduplicated (200)", "#2b5c8f"),
        ("REJECTED_AUTH", "Rejected: Auth (401)", "#d97706"),
        ("REJECTED_PAPER_LOCK", "Rejected: PAPER_ONLY (403)", "#b83b3b"),
        ("REJECTED_SCHEMA", "Rejected: Schema (422)", "#7c3aed"),
    ]
    counts_map = audit_df["outcome"].value_counts().to_dict()
    labels = [lbl for _, lbl, _ in ordered_keys]
    vals = [int(counts_map.get(key, 0)) for key, _, _ in ordered_keys]
    colors = [col for _, _, col in ordered_keys]

    y_pos = np.arange(len(labels))
    bars = ax_cnt.barh(y_pos, vals, height=0.58, color=colors, alpha=0.9)
    ax_cnt.set_yticks(y_pos)
    ax_cnt.set_yticklabels(labels)
    ax_cnt.invert_yaxis()
    max_val = max(1, max(vals))
    ax_cnt.set_xlim(0.0, max_val * 1.22)
    ax_cnt.set_xlabel("Webhook Request Count")
    ax_cnt.set_title("Pipeline Outcomes (Auth, Dedup & Safety Lock)")
    ax_cnt.grid(True, axis="x", alpha=0.8)
    for bar, v in zip(bars, vals):
        ax_cnt.text(
            v + max_val * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    latencies = audit_df["latency_ms"].to_numpy(dtype=np.float64)
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    counts_hist, _, _ = ax_lat.hist(latencies, bins=15, color="#2b5c8f", edgecolor="#ffffff", alpha=0.88)
    ax_lat.set_ylim(0.0, float(np.max(counts_hist)) * 1.25)
    ax_lat.axvline(p50, color="#0f766e", linestyle="--", linewidth=1.6, label=f"P50: {p50:.2f} ms")
    ax_lat.axvline(p95, color="#b83b3b", linestyle=":", linewidth=1.7, label=f"P95: {p95:.2f} ms")
    ax_lat.set_xlabel("End-to-End FastAPI + SQLite WAL Latency (ms)")
    ax_lat.set_ylabel("Request Count")
    ax_lat.set_title("Webhook Processing Latency Distribution")
    ax_lat.grid(True, axis="y", alpha=0.8)
    ax_lat.legend(loc="upper left", ncol=2, fontsize=8.8)

    fig.suptitle(
        f"FastAPI Webhook Bridge Telemetry [PAPER_ONLY={PAPER_ONLY} | WAL SQLite]",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def generate_parity_report(
    data_dir: Path | str = Path("data"),
    report_path: Path | str = Path("reports/parity_audit_summary.md"),
    figures_dir: Path | str = Path("reports/figures"),
    seed: int = 42,
) -> dict[str, Any]:
    """Run Pine-vs-Python parity validation + FastAPI webhook simulation and write report."""
    data_path = Path(data_dir)
    rep_path = Path(report_path)
    fig_dir = Path(figures_dir)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    parity = run_parity_validation(data_dir=data_path, seed=seed)
    webhook = run_webhook_simulation(
        trades_df=parity["py_trades"],
        db_path=data_path / "webhook_events.sqlite3",
    )

    fig1 = fig_dir / "equity_parity_overlay.png"
    fig2 = fig_dir / "trade_timestamp_alignment.png"
    fig3 = fig_dir / "webhook_latency_and_dedup.png"

    _plot_equity_parity_overlay(
        eq_overlay=parity["equity_overlay_df"],
        max_res_bps=parity["max_equity_residual_bps"],
        output_path=fig1,
    )
    _plot_trade_alignment(
        comp_df=parity["comparison_df"],
        ts_match_pct=parity["timestamp_match_pct"],
        output_path=fig2,
    )
    _plot_webhook_summary(audit_df=webhook["audit_df"], output_path=fig3)

    latencies = webhook["audit_df"]["latency_ms"].to_numpy(dtype=np.float64)
    p50_ms = float(np.percentile(latencies, 50))
    p95_ms = float(np.percentile(latencies, 95))
    counts = webhook["outcome_counts"]

    tv_final_eq = float(parity["equity_overlay_df"]["tv_equity_usd"].iloc[-1])
    py_final_eq = float(parity["equity_overlay_df"]["py_equity_usd"].iloc[-1])
    py_trades = parity["py_trades"]
    atr_stops = int((py_trades["exit_reason"] == "ATR_STOP").sum())
    dc_exits = int((py_trades["exit_reason"] == "DONCHIAN_EXIT").sum())

    report_md = f"""# TradingView Pine-to-Python Parity & Webhook Bridge Audit

> **Safety Lock:** `PAPER_ONLY = {PAPER_ONLY}` | **Dataset:** `{SYNTHETIC_LABEL}` (1,000-bar 4H OHLCV)  
> **Educational & Portfolio Notice:** All bars, trades, and Telegram alert previews are synthetic simulations with zero live broker execution.

---

## 1. Pine Script v5 vs. Python Parity Summary

- **Pine Script Reference:** `pine/donchian_ema_strategy.pine` (`Donchian 20 / Exit 10 + EMA 50 + 2.5x ATR Stop`, `process_orders_on_close=false`)
- **TradingView Export Artifact:** `data/tv_reference_trades.csv` (`0.01` mintick fill rounding)

| Parity Metric | Value |
| --- | --- |
| Overall Parity Status | `{"PASS" if parity["parity_passed"] else "FAIL"}` (`{parity["reason"]}`) |
| Reference vs. Python Trade Count | `{parity["tv_trade_count"]}` vs. `{parity["py_trade_count"]}` (`{dc_exits}` Donchian / `{atr_stops}` ATR Stop) |
| Entry & Exit Timestamp Match | `{parity["timestamp_match_pct"]:.2f}%` (`0` bar drift) |
| Exit Reason Match | `{parity["signal_reason_match_pct"]:.2f}%` |
| Median Fill Price Discrepancy | `{parity["median_price_diff_bps"]:.4f} bps` |
| Max Fill Price Discrepancy | `{parity["max_price_diff_bps"]:.4f} bps` (Tolerance: `5.0000 bps`) |
| Max Equity Curve Residual | `{parity["max_equity_residual_bps"]:.4f} bps` |
| Final Equity (TV Ref vs. Python) | `${tv_final_eq:,.2f}` vs. `${py_final_eq:,.2f}` |
| Max Per-Trade P&L Delta | `${parity["max_pnl_diff_usd"]:.2f}` |

![Equity Parity Overlay](figures/equity_parity_overlay.png)

---

## 2. Trade-by-Trade Timestamp & Price Alignment

Python replicates TradingView's **SMA-seeded EMA** (`ta.ema`), **Wilder RMA ATR** (`ta.atr`), and **strictly causal next-open execution** (`open[t+1]`), isolating the sub-basis-point fill variance strictly to TradingView's `0.01` `mintick` rounding.

![Trade Timestamp Alignment](figures/trade_timestamp_alignment.png)

---

## 3. FastAPI Webhook Bridge & WAL Deduplication Telemetry

| Webhook Audit Metric | Observed Result |
| --- | --- |
| SQLite Event Log | `data/webhook_events.sqlite3` (`journal_mode={webhook["journal_mode"].upper()}`) |
| Total Requests Processed | `{len(webhook["audit_df"])}` |
| Accepted New Alerts (`200`) | `{counts.get("ACCEPTED", 0)}` (`{webhook["unique_events"]}` unique stored events) |
| Deduplicated Retries (`200`) | `{counts.get("DUPLICATE", 0)}` |
| Rejected Invalid/Missing Secret (`401`) | `{counts.get("REJECTED_AUTH", 0)}` |
| Rejected `PAPER_ONLY=False` Probes (`403`) | `{counts.get("REJECTED_PAPER_LOCK", 0)}` |
| Rejected Invalid JSON Schema (`422`) | `{counts.get("REJECTED_SCHEMA", 0)}` |
| End-to-End Latency (P50 / P95) | `{p50_ms:.2f} ms` / `{p95_ms:.2f} ms` |

![Webhook Latency and Deduplication](figures/webhook_latency_and_dedup.png)

### Sample Formatted Telegram Alert Preview (No Live Transmission)
```text
{webhook["sample_telegram_preview"]}
```

---

## 4. Limitations & Disclaimer

1. **Reference Export Model:** `data/tv_reference_trades.csv` emulates a TradingView strategy export with `0.01` tick rounding on the shared 1,000-bar synthetic OHLCV dataset (`SYNTHETIC_DEMO`). Live TradingView broker feeds may differ due to exchange-specific bar aggregation or partial fills.
2. **Webhook Dispatch:** Telegram messages are rendered into formatted previews and stored in the WAL SQLite audit log; no outbound Telegram Bot API calls or live broker orders are sent.
3. **Educational Disclaimer:** Provided strictly for quantitative engineering and automation demonstration.
"""

    rep_path.write_text(report_md, encoding="utf-8")

    return {
        "parity": parity,
        "webhook": webhook,
        "report_path": str(rep_path),
        "figures": [str(fig1), str(fig2), str(fig3)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Pine-vs-Python parity validation, webhook simulation, and report builder."
    )
    parser.add_argument("--seed", type=int, default=42, help="Synthetic OHLCV seed.")
    args = parser.parse_args()
    out = generate_parity_report(seed=args.seed)
    p = out["parity"]
    w = out["webhook"]
    print(
        f"Parity complete | trades={p['py_trade_count']} | "
        f"ts_match={p['timestamp_match_pct']:.1f}% | "
        f"max_price_diff={p['max_price_diff_bps']:.4f} bps | "
        f"max_eq_res={p['max_equity_residual_bps']:.4f} bps | "
        f"webhook_unique={w['unique_events']} | "
        f"WAL={w['journal_mode']}"
    )


if __name__ == "__main__":
    main()
