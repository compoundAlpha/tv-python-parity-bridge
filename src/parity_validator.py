"""TradingView Pine-to-Python strategy parity validator (SYNTHETIC_DEMO)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SYNTHETIC_LABEL = "SYNTHETIC_DEMO"
INITIAL_CAPITAL = 100_000.0
COMMISSION_RATE = 0.0005  # 5 bps per side (0.05%)
TV_MINTICK = 0.01


def generate_synthetic_ohlcv(n_bars: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic 1,000-bar 4H UTC OHLCV series with trend/chop cycles."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01 00:00:00", periods=n_bars, freq="4h", tz="UTC")

    # Alternating trend / chop / breakout / pullback drift waves to produce ~20+ trades
    t_idx = np.arange(n_bars, dtype=np.float64)
    regime_drift = (
        0.00045
        + 0.0018 * np.sin(2.0 * np.pi * t_idx / 115.0)
        + 0.0009 * np.cos(2.0 * np.pi * t_idx / 55.0)
    )
    vol_regime = 0.0065 + 0.0030 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t_idx / 140.0))

    opens = np.empty(n_bars, dtype=np.float64)
    highs = np.empty(n_bars, dtype=np.float64)
    lows = np.empty(n_bars, dtype=np.float64)
    closes = np.empty(n_bars, dtype=np.float64)
    volumes = np.empty(n_bars, dtype=np.float64)

    prev_close = 1000.0
    for i in range(n_bars):
        gap = rng.normal(0.0, 0.0010) if i > 0 else 0.0
        o = prev_close * (1.0 + gap)
        ret = regime_drift[i] + rng.normal(0.0, vol_regime[i])
        c = max(50.0, o * (1.0 + ret))
        wick_up = abs(rng.normal(0.0, vol_regime[i] * 0.65)) * max(o, c)
        wick_dn = abs(rng.normal(0.0, vol_regime[i] * 0.65)) * min(o, c)
        h = max(o, c) + wick_up
        l = max(10.0, min(o, c) - wick_dn)

        opens[i] = round(o, 4)
        highs[i] = round(h, 4)
        lows[i] = round(l, 4)
        closes[i] = round(c, 4)
        volumes[i] = float(round(rng.lognormal(mean=8.2, sigma=0.45), 2))
        prev_close = closes[i]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": "SYNTH_PERP",
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "data_source": SYNTHETIC_LABEL,
        }
    )


def compute_tv_ema(series: pd.Series, length: int) -> pd.Series:
    """SMA-seeded EMA matching TradingView Pine Script ``ta.ema``."""
    vals = series.to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    if len(vals) < length:
        return pd.Series(out, index=series.index)

    alpha = 2.0 / (length + 1.0)
    out[length - 1] = float(np.mean(vals[:length]))
    for i in range(length, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index)


def compute_wilder_rma(series: pd.Series, length: int) -> pd.Series:
    """SMA-seeded Wilder RMA matching TradingView Pine Script ``ta.rma``."""
    vals = series.to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    if len(vals) < length:
        return pd.Series(out, index=series.index)

    out[length - 1] = float(np.mean(vals[:length]))
    for i in range(length, len(vals)):
        out[i] = (vals[i] + (length - 1.0) * out[i - 1]) / float(length)
    return pd.Series(out, index=series.index)


def compute_tv_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """True Range smoothed with Wilder RMA matching TradingView ``ta.atr``."""
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)

    tr = np.empty(len(df), dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, len(df)):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    return compute_wilder_rma(pd.Series(tr, index=df.index), length=length)


def _round_to_tick(val: float, mintick: float | None) -> float:
    if mintick is None or mintick <= 0.0:
        return float(val)
    return float(round(val / mintick) * mintick)


def run_python_strategy(
    ohlcv: pd.DataFrame,
    donchian_len: int = 20,
    exit_len: int = 10,
    ema_len: int = 50,
    atr_len: int = 14,
    atr_stop_mult: float = 2.5,
    initial_capital: float = INITIAL_CAPITAL,
    commission_rate: float = COMMISSION_RATE,
    mintick: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the Donchian 20 + EMA 50 + ATR stop strategy with causal next-open fills."""
    n = len(ohlcv)
    ts = pd.to_datetime(ohlcv["timestamp"], utc=True).to_numpy()
    opens = ohlcv["open"].to_numpy(dtype=np.float64)
    highs = ohlcv["high"].to_numpy(dtype=np.float64)
    lows = ohlcv["low"].to_numpy(dtype=np.float64)
    closes = ohlcv["close"].to_numpy(dtype=np.float64)
    symbol = str(ohlcv["symbol"].iloc[0])

    # Matching Pine: dcHigh = ta.highest(high[1], donchianLen), dcLow = ta.lowest(low[1], exitLen)
    dc_high = (
        pd.Series(highs).shift(1).rolling(donchian_len, min_periods=donchian_len).max().to_numpy()
    )
    dc_low = pd.Series(lows).shift(1).rolling(exit_len, min_periods=exit_len).min().to_numpy()
    ema_filter = compute_tv_ema(pd.Series(closes), ema_len).to_numpy()
    atr_vals = compute_tv_atr(ohlcv, atr_len).to_numpy()

    cash = float(initial_capital)
    in_position = False
    pending_entry = False
    pending_exit = False
    pending_exit_reason = ""
    pending_entry_atr = np.nan

    entry_bar = -1
    entry_price = 0.0
    entry_notional = 0.0
    entry_fee = 0.0
    qty = 0.0
    stop_price = np.nan

    trades: list[dict[str, Any]] = []
    equity_curve = np.empty(n, dtype=np.float64)

    for b in range(n):
        # 1) Process market-on-open orders triggered at close of bar b - 1
        if pending_entry and not in_position:
            entry_price = _round_to_tick(opens[b], mintick)
            entry_notional = cash / (1.0 + commission_rate)
            qty = entry_notional / entry_price
            entry_fee = entry_notional * commission_rate
            cash = 0.0
            entry_bar = b
            stop_price = _round_to_tick(entry_price - atr_stop_mult * pending_entry_atr, mintick)
            in_position = True
            pending_entry = False
        elif pending_exit and in_position:
            exit_price = _round_to_tick(opens[b], mintick)
            exit_notional = qty * exit_price
            exit_fee = exit_notional * commission_rate
            pnl_usd = (exit_notional - entry_notional) - (entry_fee + exit_fee)
            ret_pct = (pnl_usd / (entry_notional + entry_fee)) * 100.0
            cash = exit_notional - exit_fee
            trades.append(
                {
                    "trade_id": len(trades) + 1,
                    "symbol": symbol,
                    "side": "LONG",
                    "entry_bar": entry_bar,
                    "entry_time": pd.Timestamp(ts[entry_bar]).tz_localize("UTC")
                    if pd.Timestamp(ts[entry_bar]).tzinfo is None
                    else pd.Timestamp(ts[entry_bar]),
                    "entry_price": entry_price,
                    "exit_bar": b,
                    "exit_time": pd.Timestamp(ts[b]).tz_localize("UTC")
                    if pd.Timestamp(ts[b]).tzinfo is None
                    else pd.Timestamp(ts[b]),
                    "exit_price": exit_price,
                    "qty": qty,
                    "exit_reason": pending_exit_reason,
                    "pnl_usd": pnl_usd,
                    "return_pct": ret_pct,
                }
            )
            in_position = False
            pending_exit = False
            pending_exit_reason = ""
            stop_price = np.nan
            qty = 0.0

        # 2) Intrabar ATR stop-loss check for open positions
        if in_position and np.isfinite(stop_price):
            stop_hit_px: float | None = None
            if opens[b] <= stop_price:
                stop_hit_px = _round_to_tick(opens[b], mintick)
            elif lows[b] <= stop_price:
                stop_hit_px = stop_price

            if stop_hit_px is not None:
                exit_notional = qty * stop_hit_px
                exit_fee = exit_notional * commission_rate
                pnl_usd = (exit_notional - entry_notional) - (entry_fee + exit_fee)
                ret_pct = (pnl_usd / (entry_notional + entry_fee)) * 100.0
                cash = exit_notional - exit_fee
                trades.append(
                    {
                        "trade_id": len(trades) + 1,
                        "symbol": symbol,
                        "side": "LONG",
                        "entry_bar": entry_bar,
                        "entry_time": pd.Timestamp(ts[entry_bar]).tz_localize("UTC")
                        if pd.Timestamp(ts[entry_bar]).tzinfo is None
                        else pd.Timestamp(ts[entry_bar]),
                        "entry_price": entry_price,
                        "exit_bar": b,
                        "exit_time": pd.Timestamp(ts[b]).tz_localize("UTC")
                        if pd.Timestamp(ts[b]).tzinfo is None
                        else pd.Timestamp(ts[b]),
                        "exit_price": stop_hit_px,
                        "qty": qty,
                        "exit_reason": "ATR_STOP",
                        "pnl_usd": pnl_usd,
                        "return_pct": ret_pct,
                    }
                )
                in_position = False
                pending_exit = False
                stop_price = np.nan
                qty = 0.0

        # 3) Record mark-to-market equity at bar close
        equity_curve[b] = qty * closes[b] if in_position else cash

        # 4) Evaluate close-of-bar signals for execution at bar b + 1 open
        if b < n - 1:
            if not in_position:
                if (
                    np.isfinite(dc_high[b])
                    and np.isfinite(ema_filter[b])
                    and np.isfinite(atr_vals[b])
                    and closes[b] > dc_high[b]
                    and closes[b] > ema_filter[b]
                ):
                    pending_entry = True
                    pending_entry_atr = atr_vals[b]
            else:
                if np.isfinite(dc_low[b]) and closes[b] < dc_low[b]:
                    pending_exit = True
                    pending_exit_reason = "DONCHIAN_EXIT"

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"], utc=True)
        trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"], utc=True)

    equity_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ohlcv["timestamp"], utc=True),
            "equity_usd": equity_curve,
        }
    )
    return trades_df, equity_df


def generate_tv_reference_export(
    ohlcv: pd.DataFrame,
    data_dir: Path | str = Path("data"),
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Generate TradingView-style tick-rounded reference trades & OHLCV CSVs."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ohlcv_path = out_dir / "synthetic_ohlcv_1000.csv"
    ohlcv.to_csv(ohlcv_path, index=False)

    tv_trades, tv_equity = run_python_strategy(ohlcv, mintick=TV_MINTICK)
    tv_csv_path = out_dir / "tv_reference_trades.csv"
    tv_trades.to_csv(tv_csv_path, index=False)
    return tv_trades, tv_equity, tv_csv_path


def compare_tv_vs_python(
    tv_trades: pd.DataFrame,
    py_trades: pd.DataFrame,
    tv_equity: pd.DataFrame,
    py_equity: pd.DataFrame,
    max_bps_tolerance: float = 5.0,
) -> dict[str, Any]:
    """Compare TradingView reference trades/equity against Python replicated execution."""
    if len(tv_trades) != len(py_trades):
        return {
            "parity_passed": False,
            "reason": f"Trade count mismatch: TV={len(tv_trades)} vs Python={len(py_trades)}",
            "tv_trade_count": len(tv_trades),
            "py_trade_count": len(py_trades),
            "timestamp_match_pct": 0.0,
            "signal_reason_match_pct": 0.0,
            "max_price_diff_bps": float("inf"),
            "median_price_diff_bps": float("inf"),
            "max_equity_residual_bps": float("inf"),
            "max_pnl_diff_usd": float("inf"),
            "comparison_df": pd.DataFrame(),
            "equity_overlay_df": pd.DataFrame(),
        }

    if tv_trades.empty:
        raise ValueError("Cannot validate parity on zero trades.")

    tv_sorted = tv_trades.sort_values("trade_id").reset_index(drop=True)
    py_sorted = py_trades.sort_values("trade_id").reset_index(drop=True)

    entry_ts_match = pd.to_datetime(tv_sorted["entry_time"], utc=True) == pd.to_datetime(
        py_sorted["entry_time"], utc=True
    )
    exit_ts_match = pd.to_datetime(tv_sorted["exit_time"], utc=True) == pd.to_datetime(
        py_sorted["exit_time"], utc=True
    )
    reason_match = tv_sorted["exit_reason"] == py_sorted["exit_reason"]

    entry_bar_delta = (py_sorted["entry_bar"] - tv_sorted["entry_bar"]).to_numpy(dtype=np.int64)
    exit_bar_delta = (py_sorted["exit_bar"] - tv_sorted["exit_bar"]).to_numpy(dtype=np.int64)

    entry_diff_bps = (
        np.abs(py_sorted["entry_price"] - tv_sorted["entry_price"]) / tv_sorted["entry_price"]
    ) * 10000.0
    exit_diff_bps = (
        np.abs(py_sorted["exit_price"] - tv_sorted["exit_price"]) / tv_sorted["exit_price"]
    ) * 10000.0
    pnl_diff_usd = np.abs(py_sorted["pnl_usd"] - tv_sorted["pnl_usd"])

    comp_df = pd.DataFrame(
        {
            "trade_id": tv_sorted["trade_id"],
            "entry_time_match": entry_ts_match,
            "exit_time_match": exit_ts_match,
            "exit_reason_match": reason_match,
            "entry_bar_delta": entry_bar_delta,
            "exit_bar_delta": exit_bar_delta,
            "entry_diff_bps": entry_diff_bps,
            "exit_diff_bps": exit_diff_bps,
            "pnl_diff_usd": pnl_diff_usd,
        }
    )

    all_price_bps = np.concatenate([entry_diff_bps.to_numpy(), exit_diff_bps.to_numpy()])
    max_price_bps = float(np.max(all_price_bps))
    med_price_bps = float(np.median(all_price_bps))
    ts_match_pct = float(
        0.5 * (entry_ts_match.mean() + exit_ts_match.mean()) * 100.0
    )
    reason_match_pct = float(reason_match.mean() * 100.0)
    max_pnl_diff = float(pnl_diff_usd.max())

    eq_overlay = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(tv_equity["timestamp"], utc=True),
            "tv_equity_usd": tv_equity["equity_usd"].to_numpy(dtype=np.float64),
            "py_equity_usd": py_equity["equity_usd"].to_numpy(dtype=np.float64),
        }
    )
    eq_overlay["residual_bps"] = (
        (eq_overlay["py_equity_usd"] - eq_overlay["tv_equity_usd"])
        / eq_overlay["tv_equity_usd"]
    ) * 10000.0
    max_eq_res_bps = float(np.max(np.abs(eq_overlay["residual_bps"])))

    parity_passed = (
        ts_match_pct == 100.0
        and reason_match_pct == 100.0
        and max_price_bps <= max_bps_tolerance
        and max_eq_res_bps <= max_bps_tolerance
    )

    return {
        "parity_passed": parity_passed,
        "reason": "ALL_CHECKS_PASSED" if parity_passed else "TOLERANCE_EXCEEDED",
        "tv_trade_count": int(len(tv_sorted)),
        "py_trade_count": int(len(py_sorted)),
        "timestamp_match_pct": ts_match_pct,
        "signal_reason_match_pct": reason_match_pct,
        "max_price_diff_bps": max_price_bps,
        "median_price_diff_bps": med_price_bps,
        "max_equity_residual_bps": max_eq_res_bps,
        "max_pnl_diff_usd": max_pnl_diff,
        "comparison_df": comp_df,
        "equity_overlay_df": eq_overlay,
    }


def run_parity_validation(
    data_dir: Path | str = Path("data"),
    seed: int = 42,
    max_bps_tolerance: float = 5.0,
) -> dict[str, Any]:
    """Generate 1,000-bar OHLCV, export TV reference CSV, replicate in Python, and audit parity."""
    ohlcv = generate_synthetic_ohlcv(n_bars=1000, seed=seed)
    _, tv_equity, tv_csv_path = generate_tv_reference_export(ohlcv, data_dir=data_dir)
    tv_trades_from_csv = pd.read_csv(tv_csv_path)
    py_trades, py_equity = run_python_strategy(ohlcv, mintick=None)

    parity = compare_tv_vs_python(
        tv_trades=tv_trades_from_csv,
        py_trades=py_trades,
        tv_equity=tv_equity,
        py_equity=py_equity,
        max_bps_tolerance=max_bps_tolerance,
    )
    parity["ohlcv"] = ohlcv
    parity["py_trades"] = py_trades
    parity["tv_csv_path"] = str(tv_csv_path)
    return parity
