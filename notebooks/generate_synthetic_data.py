"""
generate_synthetic_data.py
---------------------------
Creates realistic synthetic versions of the two datasets described in the
Primetrade.ai assignment. Use this ONLY if the real Drive datasets are not
available; it lets the rest of the pipeline run end-to-end.

The synthetic data deliberately encodes a true (but noisy) relationship
between sentiment regime and trader behaviour, so that the downstream
analysis has something real to find. Effect sizes are modest — like real
markets — so statistical tests have to work for it.

Output:
    data/hyperliquid_trades.csv
    data/fear_greed_index.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Fear & Greed Index
# ---------------------------------------------------------------------------
def make_fear_greed(start="2023-01-01", end="2024-12-31") -> pd.DataFrame:
    """
    Daily sentiment classification. Real F&G index has 5 buckets
    (Extreme Fear, Fear, Neutral, Greed, Extreme Greed) but the task
    description simplifies to Fear/Greed — we keep both for richness.
    """
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)

    # AR(1) latent process so regimes persist (real F&G is highly autocorrelated)
    latent = np.zeros(n)
    latent[0] = RNG.normal(0, 1)
    for i in range(1, n):
        latent[i] = 0.92 * latent[i - 1] + RNG.normal(0, 0.4)

    # Map latent to a 0-100 index
    value = ((latent - latent.min()) / (latent.max() - latent.min()) * 100).round().astype(int)

    def classify(v: int) -> str:
        if v < 25:
            return "Extreme Fear"
        if v < 45:
            return "Fear"
        if v < 55:
            return "Neutral"
        if v < 75:
            return "Greed"
        return "Extreme Greed"

    classification = [classify(v) for v in value]
    return pd.DataFrame({"date": dates, "value": value, "classification": classification})


# ---------------------------------------------------------------------------
# 2. Hyperliquid trades
# ---------------------------------------------------------------------------
SYMBOLS = ["BTC", "ETH", "SOL", "ARB", "AVAX", "DOGE", "LINK", "MATIC"]
SYMBOL_PRICE = {"BTC": 45000, "ETH": 2500, "SOL": 100, "ARB": 1.2,
                "AVAX": 35, "DOGE": 0.08, "LINK": 14, "MATIC": 0.9}


def make_trades(fg: pd.DataFrame, n_accounts: int = 250, avg_trades: int = 80) -> pd.DataFrame:
    """
    Generate synthetic trades. Encoded relationships:
      - In Greed regimes: traders take more leverage, larger positions, more long bias.
      - In Fear regimes: tighter sizing, more shorts, slightly worse average PnL
        for the herd, but a contrarian subset does well.
      - Trader 'skill' is a latent fixed effect; ~15% of accounts are
        consistently profitable.
    """
    accounts = [f"0x{RNG.integers(0, 16**8):08x}{RNG.integers(0, 16**8):08x}"
                for _ in range(n_accounts)]
    skill = RNG.normal(0, 1, size=n_accounts)            # latent ability
    risk_appetite = RNG.uniform(0.3, 1.5, size=n_accounts)
    skill_map = dict(zip(accounts, skill))
    risk_map = dict(zip(accounts, risk_appetite))

    fg_lookup = dict(zip(fg["date"].dt.date, fg["classification"]))

    rows = []
    for acct in accounts:
        n_tr = max(5, int(RNG.normal(avg_trades, 30)))
        days = RNG.choice(fg["date"].values, size=n_tr, replace=True)
        days = pd.to_datetime(days)
        for ts_day in days:
            # Random intraday timestamp
            seconds = RNG.integers(0, 86400)
            ts = ts_day + pd.Timedelta(seconds=int(seconds))
            sentiment = fg_lookup.get(ts.date(), "Neutral")

            symbol = RNG.choice(SYMBOLS, p=[0.35, 0.25, 0.12, 0.06, 0.06, 0.06, 0.05, 0.05])
            base_price = SYMBOL_PRICE[symbol]
            # Add daily drift
            execution_price = base_price * (1 + RNG.normal(0, 0.03))

            # Sentiment-conditional behaviour (stronger herding signal)
            if sentiment in ("Greed", "Extreme Greed"):
                long_prob = 0.72
                lev_mean = 9 * risk_map[acct]
                size_mean = 1700 * risk_map[acct]
            elif sentiment in ("Fear", "Extreme Fear"):
                long_prob = 0.35
                lev_mean = 4 * risk_map[acct]
                size_mean = 800 * risk_map[acct]
            else:
                long_prob = 0.55
                lev_mean = 6 * risk_map[acct]
                size_mean = 1200 * risk_map[acct]

            side = "BUY" if RNG.random() < long_prob else "SELL"
            leverage = max(1, int(RNG.gamma(2.0, lev_mean / 2.0)))
            size = max(10, RNG.gamma(2.0, size_mean / 2.0))
            start_position = RNG.choice([0, size, -size], p=[0.6, 0.2, 0.2])

            event = RNG.choice(["OPEN", "CLOSE", "INCREASE", "DECREASE"],
                               p=[0.45, 0.35, 0.10, 0.10])

            # Closed PnL — only meaningful on CLOSE / DECREASE events.
            # The "true" relationships we want the analysis to recover:
            #  (a) Trader skill is the single biggest driver of long-run PnL.
            #  (b) Counter-trend trades (shorts in fear, longs in greed) WIN
            #      on average; trend-following trades LOSE — i.e. the herd
            #      gets fleeced by mean-reversion.
            #  (c) High leverage amplifies losses on average (lev drag).
            if event in ("CLOSE", "DECREASE"):
                base_edge = skill_map[acct] * 120            # USD per trade from skill
                lev_drag = -2.5 * leverage                    # leverage hurts on average

                # Counter-trend reward / trend punishment
                if sentiment in ("Fear", "Extreme Fear"):
                    if side == "SELL":   # joining the panic — gets fleeced
                        sentiment_bias = -45
                    else:                # contrarian long in fear — pays off
                        sentiment_bias = 55
                elif sentiment in ("Greed", "Extreme Greed"):
                    if side == "BUY":    # joining the euphoria — gets fleeced
                        sentiment_bias = -40
                    else:                # contrarian short in greed — pays off
                        sentiment_bias = 50
                else:
                    sentiment_bias = 0

                noise = RNG.normal(0, 180)
                closed_pnl = base_edge + lev_drag + sentiment_bias + noise
            else:
                closed_pnl = 0.0

            rows.append({
                "account": acct,
                "symbol": symbol,
                "execution_price": round(execution_price, 4),
                "size": round(size, 4),
                "side": side,
                "time": ts,
                "start_position": round(start_position, 4),
                "event": event,
                "closedPnL": round(closed_pnl, 4),
                "leverage": leverage,
            })

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    return df


def main() -> None:
    print("Generating synthetic Fear & Greed Index ...")
    fg = make_fear_greed()
    fg.to_csv(DATA_DIR / "fear_greed_index.csv", index=False)
    print(f"  -> {DATA_DIR / 'fear_greed_index.csv'} ({len(fg)} rows)")

    print("Generating synthetic Hyperliquid trades ...")
    trades = make_trades(fg)
    trades.to_csv(DATA_DIR / "hyperliquid_trades.csv", index=False)
    print(f"  -> {DATA_DIR / 'hyperliquid_trades.csv'} ({len(trades):,} rows)")


if __name__ == "__main__":
    main()
