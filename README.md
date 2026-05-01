# Trader Performance vs. Bitcoin Market Sentiment

**Author:** Prakhar
**Submission for:** Primetrade.ai — Junior Data Scientist (Trader Behaviour) assignment

This project explores the relationship between Bitcoin market sentiment (Fear & Greed Index)
and trader performance on Hyperliquid, a perpetual futures DEX.

## Project Structure

```
primetrade_project/
├── data/                          # Raw input datasets
│   ├── hyperliquid_trades.csv     # Historical trader data
│   └── fear_greed_index.csv       # BTC sentiment classification
├── notebooks/
│   └── analysis.ipynb             # Main analysis notebook
├── outputs/                       # Processed datasets & model artifacts
├── figures/                       # All charts (PNG)
├── reports/
│   └── final_report.docx          # Written summary of findings
└── README.md
```

## How to Run

1. Place the two raw CSV files in `data/`:
   - `hyperliquid_trades.csv` — from the Drive link in the task brief
   - `fear_greed_index.csv` — from the Drive link in the task brief
2. Install dependencies: `pip install -r requirements.txt`
3. Open `notebooks/analysis.ipynb` and run all cells

## Reproducibility

- Random seed `42` is fixed throughout for stochastic operations
- Train/test split is time-based (no leakage from future to past)
- All figures and processed data are regenerated from the notebook

## Methodology Summary

1. **Data ingestion & cleaning** — type coercion, deduplication, timezone normalization
2. **Merge** — joins trades to daily sentiment on `date(time)`
3. **EDA** — distributions, sentiment regime breakdown, per-trader aggregates
4. **Statistical testing** — Mann-Whitney U on PnL by regime, effect sizes
5. **Behavioral feature engineering** — leverage, position sizing, win rate, hold time
6. **Trader clustering** — KMeans on behavioral features → archetype identification
7. **Predictive modeling** — XGBoost classifier for trade profitability
8. **Strategy backtest** — toy long/short rule based on regime + leverage signal
9. **Insights** — what works in Fear vs. Greed, which trader types to back
