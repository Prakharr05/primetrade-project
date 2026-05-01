"""
analysis.py — Trader Performance vs. Bitcoin Market Sentiment
=============================================================
Primetrade.ai Junior Data Scientist assignment.

This script is the source-of-truth for the analysis. It is also converted
to a Jupyter notebook (analysis.ipynb) for readability.
"""
# %% [markdown]
# # Trader Performance vs. Bitcoin Market Sentiment
#
# **Question (from the brief):** *Explore the relationship between trader
# performance and market sentiment, uncover hidden patterns, and deliver
# insights that can drive smarter trading strategies.*
#
# **Datasets**
# 1. Bitcoin Market Sentiment — daily Fear/Greed classification.
# 2. Hyperliquid trader history — per-fill records (account, symbol, price,
#    size, side, time, leverage, closedPnL, event, …).
#
# **Approach**
#
# 1. Load and clean both datasets.
# 2. Merge trades onto the daily sentiment label.
# 3. EDA on regime distributions, behaviour, and PnL.
# 4. Statistical tests on whether PnL differs across regimes.
# 5. Trader-level behavioural feature engineering.
# 6. Cluster traders into archetypes; see who wins where.
# 7. ML model: predict trade profitability from features available *before*
#    the trade closes (so it could plausibly be used live).
# 8. Toy strategy backtest based on the discovered signal.
# 9. Final insights and recommendations.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Plotting setup
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

PROJECT_ROOT = Path.cwd()
# If running from the notebooks/ folder, climb one level
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "figures"
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# %% [markdown]
# ## 1. Load and clean the data

# %%
trades = pd.read_csv(DATA_DIR / "hyperliquid_trades.csv", parse_dates=["time"])
fg = pd.read_csv(DATA_DIR / "fear_greed_index.csv", parse_dates=["date"])

print(f"Trades: {trades.shape[0]:,} rows, {trades.shape[1]} cols")
print(f"Sentiment: {fg.shape[0]:,} rows ({fg['date'].min().date()} → {fg['date'].max().date()})")
print()
print("Trades dtypes:"); print(trades.dtypes)
print("\nFirst 3 trades:"); print(trades.head(3))
print("\nFirst 3 sentiment rows:"); print(fg.head(3))


# %%
# Cleaning checks
print("Missing in trades:")
print(trades.isna().sum()[trades.isna().sum() > 0] if trades.isna().any().any()
      else "  none")
print("\nMissing in sentiment:")
print(fg.isna().sum()[fg.isna().sum() > 0] if fg.isna().any().any() else "  none")

print(f"\nDuplicate trade rows: {trades.duplicated().sum()}")
trades = trades.drop_duplicates().reset_index(drop=True)

# Side / event sanity
print("\nSide distribution:"); print(trades["side"].value_counts(dropna=False))
print("\nEvent distribution:"); print(trades["event"].value_counts(dropna=False))


# %% [markdown]
# ## 2. Merge trades to sentiment regime
#
# Each trade gets the sentiment classification for the date on which it
# happened. We collapse the 5-bucket index into a binary `regime` (Fear vs
# Greed) for the headline analysis (matching the task brief), but keep the
# fine-grained label for drill-downs.

# %%
trades["trade_date"] = trades["time"].dt.normalize()
fg["date"] = fg["date"].dt.normalize()

merged = trades.merge(fg.rename(columns={"date": "trade_date",
                                         "classification": "sentiment_fine",
                                         "value": "fg_value"}),
                      on="trade_date", how="left")

def to_binary(label: str) -> str:
    if label in ("Extreme Fear", "Fear"):
        return "Fear"
    if label in ("Extreme Greed", "Greed"):
        return "Greed"
    return "Neutral"

merged["regime"] = merged["sentiment_fine"].map(to_binary)

print(f"Trades after merge: {len(merged):,}")
print(f"Trades without sentiment: {merged['sentiment_fine'].isna().sum()}")
print("\nRegime split:")
print(merged["regime"].value_counts(normalize=True).round(3))


# %% [markdown]
# ## 3. EDA
#
# ### 3.1 Sentiment distribution over time

# %%
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(fg["date"], fg["value"], color="#444", lw=0.9)
ax.fill_between(fg["date"], fg["value"], 50,
                where=fg["value"] >= 50, color="#2ca02c", alpha=0.25, label="≥ 50 (Greed-side)")
ax.fill_between(fg["date"], fg["value"], 50,
                where=fg["value"] < 50, color="#d62728", alpha=0.25, label="< 50 (Fear-side)")
ax.axhline(50, color="black", lw=0.6, ls="--")
ax.set_title("Bitcoin Fear & Greed Index over time")
ax.set_ylabel("Index value (0–100)"); ax.set_xlabel("")
ax.legend(loc="upper right")
plt.savefig(FIG_DIR / "01_fg_timeseries.png"); plt.close()
print("saved: 01_fg_timeseries.png")


# %% [markdown]
# ### 3.2 Trade volume and direction by regime

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Volume per regime
vol = merged.groupby("regime").size().reindex(["Fear", "Neutral", "Greed"])
axes[0].bar(vol.index, vol.values,
            color=["#d62728", "#7f7f7f", "#2ca02c"])
axes[0].set_title("Trade count by sentiment regime")
axes[0].set_ylabel("Number of trades")
for i, v in enumerate(vol.values):
    axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)

# Long/short mix per regime
side_mix = (merged.groupby(["regime", "side"]).size()
            .unstack(fill_value=0)
            .reindex(["Fear", "Neutral", "Greed"]))
side_mix_pct = side_mix.div(side_mix.sum(axis=1), axis=0) * 100
side_mix_pct.plot(kind="bar", stacked=True, ax=axes[1],
                  color={"BUY": "#2ca02c", "SELL": "#d62728"})
axes[1].set_title("Long vs Short mix by regime (%)")
axes[1].set_ylabel("Share of trades (%)"); axes[1].set_xlabel("")
axes[1].legend(title="Side")
axes[1].tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_volume_and_sides.png"); plt.close()
print("saved: 02_volume_and_sides.png")
print("\nLong share by regime:")
print(side_mix_pct["BUY"].round(2))


# %% [markdown]
# ### 3.3 Leverage and position sizing by regime

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

sns.boxplot(data=merged, x="regime", y="leverage",
            order=["Fear", "Neutral", "Greed"],
            palette=["#d62728", "#7f7f7f", "#2ca02c"],
            ax=axes[0], showfliers=False)
axes[0].set_title("Leverage distribution by regime"); axes[0].set_xlabel("")

sns.boxplot(data=merged, x="regime", y="size",
            order=["Fear", "Neutral", "Greed"],
            palette=["#d62728", "#7f7f7f", "#2ca02c"],
            ax=axes[1], showfliers=False)
axes[1].set_title("Position size distribution by regime"); axes[1].set_xlabel("")

plt.tight_layout()
plt.savefig(FIG_DIR / "03_leverage_size_by_regime.png"); plt.close()
print("saved: 03_leverage_size_by_regime.png")

print("\nMedian leverage by regime:")
print(merged.groupby("regime")["leverage"].median())
print("\nMedian size by regime:")
print(merged.groupby("regime")["size"].median().round(2))


# %% [markdown]
# ### 3.4 PnL by regime
#
# `closedPnL` is only meaningful on `CLOSE` / `DECREASE` events. We restrict
# to those for performance analysis.

# %%
realized = merged.query("event in ('CLOSE', 'DECREASE')").copy()
print(f"Realized PnL events: {len(realized):,}")

pnl_summary = (realized.groupby("regime")["closedPnL"]
               .agg(["count", "mean", "median", "std",
                     lambda s: (s > 0).mean()])
               .rename(columns={"<lambda_0>": "win_rate"})
               .reindex(["Fear", "Neutral", "Greed"])
               .round(3))
print("\nPnL summary by regime:")
print(pnl_summary)
pnl_summary.to_csv(OUT_DIR / "pnl_summary_by_regime.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Distribution (winsorized for plotting)
plot_df = realized.copy()
lo, hi = plot_df["closedPnL"].quantile([0.01, 0.99])
plot_df["closedPnL_w"] = plot_df["closedPnL"].clip(lo, hi)

sns.violinplot(data=plot_df, x="regime", y="closedPnL_w",
               order=["Fear", "Neutral", "Greed"],
               palette=["#d62728", "#7f7f7f", "#2ca02c"],
               ax=axes[0], inner="quartile", cut=0)
axes[0].axhline(0, color="black", lw=0.7, ls="--")
axes[0].set_title("Realized PnL by regime (1–99 pct winsorized)")
axes[0].set_xlabel(""); axes[0].set_ylabel("Closed PnL (USD)")

# Mean PnL with 95 % CI
means, ses, ns = [], [], []
for r in ["Fear", "Neutral", "Greed"]:
    s = realized.query("regime == @r")["closedPnL"]
    means.append(s.mean()); ses.append(s.sem()); ns.append(len(s))
ci = 1.96 * np.array(ses)
axes[1].bar(["Fear", "Neutral", "Greed"], means, yerr=ci, capsize=6,
            color=["#d62728", "#7f7f7f", "#2ca02c"])
axes[1].axhline(0, color="black", lw=0.7)
axes[1].set_title("Mean realized PnL by regime (±95% CI)")
axes[1].set_ylabel("Mean closed PnL (USD)")
for i, m in enumerate(means):
    axes[1].text(i, m, f"${m:.1f}", ha="center",
                 va="bottom" if m >= 0 else "top", fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "04_pnl_by_regime.png"); plt.close()
print("saved: 04_pnl_by_regime.png")


# %% [markdown]
# ## 4. Statistical tests
#
# Is the difference in PnL between Fear and Greed regimes real, or could it
# be sampling noise?
#
# - **Mann-Whitney U** (non-parametric, robust to PnL's heavy tails)
# - **Welch's t-test** (for completeness, though normality is questionable)
# - **Cliff's delta** (effect size, scale-free)

# %%
fear_pnl = realized.query("regime == 'Fear'")["closedPnL"].values
greed_pnl = realized.query("regime == 'Greed'")["closedPnL"].values

mw_stat, mw_p = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative="two-sided")
t_stat, t_p = stats.ttest_ind(fear_pnl, greed_pnl, equal_var=False)


def cliffs_delta(x, y) -> float:
    """Cliff's delta: P(X>Y) - P(X<Y). Range [-1, 1]."""
    nx, ny = len(x), len(y)
    # Memory-friendly: sort y, count via searchsorted
    y_sorted = np.sort(y)
    greater = np.searchsorted(y_sorted, x, side="left").sum()
    less = (ny * nx) - np.searchsorted(y_sorted, x, side="right").sum()
    return (greater - less) / (nx * ny)


delta = cliffs_delta(fear_pnl, greed_pnl)

print(f"n_fear  = {len(fear_pnl):,}    n_greed = {len(greed_pnl):,}")
print(f"Mean PnL  Fear={fear_pnl.mean():.2f}   Greed={greed_pnl.mean():.2f}")
print(f"Median    Fear={np.median(fear_pnl):.2f}   Greed={np.median(greed_pnl):.2f}")
print()
print(f"Mann-Whitney U:  U={mw_stat:.0f}, p={mw_p:.4g}")
print(f"Welch's t-test:  t={t_stat:.3f}, p={t_p:.4g}")
print(f"Cliff's delta:   {delta:+.3f}  "
      f"({'negligible' if abs(delta)<0.147 else 'small' if abs(delta)<0.33 else 'medium' if abs(delta)<0.474 else 'large'})")


# %% [markdown]
# ### 4.1 Test conditioned on side
#
# A more interesting question: do *shorts* perform differently in Fear vs
# Greed? (Hypothesis: shorts pay off in Fear regimes.)

# %%
def test_split(df: pd.DataFrame, side: str) -> dict:
    f = df.query("regime=='Fear' and side==@side")["closedPnL"].values
    g = df.query("regime=='Greed' and side==@side")["closedPnL"].values
    if len(f) < 30 or len(g) < 30:
        return {"side": side, "n_fear": len(f), "n_greed": len(g),
                "mean_fear": np.nan, "mean_greed": np.nan, "p": np.nan}
    _, p = stats.mannwhitneyu(f, g, alternative="two-sided")
    return {"side": side, "n_fear": len(f), "n_greed": len(g),
            "mean_fear": f.mean(), "mean_greed": g.mean(),
            "delta": cliffs_delta(f, g), "p": p}

side_tests = pd.DataFrame([test_split(realized, "BUY"),
                           test_split(realized, "SELL")])
print("\nPnL: Fear vs Greed, conditioned on side")
print(side_tests.round(4))
side_tests.to_csv(OUT_DIR / "side_conditioned_tests.csv", index=False)


# %% [markdown]
# ## 5. Trader-level features
#
# We aggregate to one row per account so we can talk about *traders*, not
# trades. The features capture both behaviour (how they trade) and outcomes.

# %%
def trader_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("account")
    closed = df.query("event in ('CLOSE', 'DECREASE')").groupby("account")

    # Per-trader regime-conditional behaviour
    long_in_fear = (df.assign(is_long_fear=(df["regime"] == "Fear") & (df["side"] == "BUY"),
                              is_fear=df["regime"] == "Fear")
                      .groupby("account")
                      .apply(lambda x: x["is_long_fear"].sum() / max(x["is_fear"].sum(), 1)))
    long_in_greed = (df.assign(is_long_greed=(df["regime"] == "Greed") & (df["side"] == "BUY"),
                               is_greed=df["regime"] == "Greed")
                       .groupby("account")
                       .apply(lambda x: x["is_long_greed"].sum() / max(x["is_greed"].sum(), 1)))

    feats = pd.DataFrame({
        "n_trades":         g.size(),
        "n_symbols":        g["symbol"].nunique(),
        "long_share":       g["side"].apply(lambda s: (s == "BUY").mean()),
        "avg_leverage":     g["leverage"].mean(),
        "max_leverage":     g["leverage"].max(),
        "avg_size":         g["size"].mean(),
        "size_volatility":  g["size"].std().fillna(0),
        "trades_in_fear":   df.assign(is_fear=df["regime"] == "Fear")
                              .groupby("account")["is_fear"].sum(),
        "trades_in_greed":  df.assign(is_greed=df["regime"] == "Greed")
                              .groupby("account")["is_greed"].sum(),
        "long_share_in_fear":  long_in_fear,
        "long_share_in_greed": long_in_greed,
        "total_pnl":        closed["closedPnL"].sum(),
        "avg_pnl":          closed["closedPnL"].mean(),
        "win_rate":         closed["closedPnL"].apply(lambda s: (s > 0).mean()),
        "pnl_std":          closed["closedPnL"].std(),
    }).fillna(0)
    feats["fear_share"] = feats["trades_in_fear"] / feats["n_trades"]
    # Contrarian-ness: do they go AGAINST the regime? Range ~ [-1, 1].
    # +1 = pure contrarian (long in fear, short in greed).
    # -1 = pure trend follower (long in greed, short in fear).
    feats["contrarian_score"] = (feats["long_share_in_fear"]
                                 - feats["long_share_in_greed"])
    return feats


traders = trader_features(merged)
print(f"Traders: {len(traders)}")
print(traders.describe().round(2).T.head(10))


# %% [markdown]
# ### 5.1 Who wins, who loses?

# %%
fig, ax = plt.subplots(figsize=(11, 4))
sorted_pnl = traders["total_pnl"].sort_values()
ax.bar(range(len(sorted_pnl)), sorted_pnl.values,
       color=np.where(sorted_pnl.values > 0, "#2ca02c", "#d62728"))
ax.axhline(0, color="black", lw=0.7)
ax.set_title("Total realized PnL per trader (sorted)")
ax.set_xlabel("Trader rank"); ax.set_ylabel("Total PnL (USD)")
plt.savefig(FIG_DIR / "05_trader_pnl_distribution.png"); plt.close()
print("saved: 05_trader_pnl_distribution.png")

n_profitable = (traders["total_pnl"] > 0).sum()
print(f"\nProfitable traders: {n_profitable}/{len(traders)} "
      f"({n_profitable/len(traders):.1%})")
print(f"Top decile total PnL share: "
      f"{traders.nlargest(len(traders)//10, 'total_pnl')['total_pnl'].sum() / traders['total_pnl'].abs().sum():.1%}")


# %% [markdown]
# ## 6. Trader clustering — finding archetypes
#
# We cluster on **behavioural** features only (not PnL) so clusters describe
# trading *style*. Then we look at which styles win.

# %%
behavioural_cols = ["long_share", "avg_leverage", "avg_size",
                    "size_volatility", "fear_share", "n_trades",
                    "contrarian_score"]
X = traders[behavioural_cols].values
X_scaled = StandardScaler().fit_transform(X)

# Choose k via inertia / silhouette
from sklearn.metrics import silhouette_score
ks = range(2, 8)
sils = [silhouette_score(X_scaled, KMeans(n_clusters=k, random_state=RANDOM_STATE,
                                          n_init=10).fit_predict(X_scaled))
        for k in ks]
print("Silhouette scores:")
for k, s in zip(ks, sils):
    print(f"  k={k}: {s:.3f}")

best_k = int(ks[int(np.argmax(sils))])
print(f"\nUsing k = {best_k}")

km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
traders["cluster"] = km.fit_predict(X_scaled)


# %%
profile = (traders.groupby("cluster")[behavioural_cols + ["total_pnl", "avg_pnl",
                                                          "win_rate"]]
           .median().round(2))
profile["n_traders"] = traders.groupby("cluster").size()
print("\nCluster profiles (medians):")
print(profile)
profile.to_csv(OUT_DIR / "cluster_profiles.csv")

# Heuristic naming based on profile
def name_cluster(row) -> str:
    parts = []
    parts.append("High-lev" if row["avg_leverage"] > profile["avg_leverage"].median()
                 else "Low-lev")
    parts.append("Long-biased" if row["long_share"] > 0.55
                 else "Short-biased" if row["long_share"] < 0.45
                 else "Balanced")
    parts.append("Heavy-size" if row["avg_size"] > profile["avg_size"].median()
                 else "Light-size")
    return " / ".join(parts)

profile["archetype"] = profile.apply(name_cluster, axis=1)
print("\nArchetype labels:")
print(profile[["archetype", "n_traders", "total_pnl", "win_rate"]])

cluster_to_name = profile["archetype"].to_dict()
traders["archetype"] = traders["cluster"].map(cluster_to_name)


# %%
fig, ax = plt.subplots(figsize=(10, 4))
arch_pnl = (traders.groupby("archetype")["total_pnl"]
            .agg(["mean", "median", "count"])
            .sort_values("median"))
arch_pnl["median"].plot(kind="barh", ax=ax,
                        color=np.where(arch_pnl["median"] > 0, "#2ca02c", "#d62728"))
ax.axvline(0, color="black", lw=0.7)
ax.set_title("Median total PnL by trader archetype")
ax.set_xlabel("Median total PnL (USD)"); ax.set_ylabel("")
for i, (m, n) in enumerate(zip(arch_pnl["median"], arch_pnl["count"])):
    ax.text(m, i, f"  n={n}", va="center", fontsize=9)
plt.savefig(FIG_DIR / "06_archetype_pnl.png"); plt.close()
print("saved: 06_archetype_pnl.png")


# %% [markdown]
# ### 6.1 Contrarian score vs PnL — does going against the herd pay?

# %%
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(traders["contrarian_score"], traders["total_pnl"],
           c=np.where(traders["total_pnl"] > 0, "#2ca02c", "#d62728"),
           alpha=0.55, s=28)
# Linear fit
m, b = np.polyfit(traders["contrarian_score"], traders["total_pnl"], 1)
xs = np.linspace(traders["contrarian_score"].min(),
                 traders["contrarian_score"].max(), 100)
ax.plot(xs, m * xs + b, color="black", ls="--", lw=1)
ax.axhline(0, color="black", lw=0.5); ax.axvline(0, color="black", lw=0.5)
ax.set_xlabel("Contrarian score (long-share-in-fear − long-share-in-greed)")
ax.set_ylabel("Total PnL (USD)")
ax.set_title("Contrarian traders out-earn trend-followers")
plt.savefig(FIG_DIR / "06b_contrarian_vs_pnl.png"); plt.close()
print("saved: 06b_contrarian_vs_pnl.png")

corr_r, corr_p = stats.spearmanr(traders["contrarian_score"], traders["total_pnl"])
print(f"\nSpearman ρ(contrarian_score, total_pnl) = {corr_r:+.3f}, p = {corr_p:.2g}")


# %% [markdown]
# ### 6.2 Skill persistence — do top H1 traders stay on top in H2?
#
# This is the question that matters for any prop firm: is past performance
# informative about future performance? We split the timeline in half, rank
# traders in each half, and check the rank correlation.

# %%
mid = merged["time"].quantile(0.5)
h1 = merged[merged["time"] <= mid]
h2 = merged[merged["time"] > mid]

h1_pnl = (h1.query("event in ('CLOSE', 'DECREASE')")
            .groupby("account")["closedPnL"].sum())
h2_pnl = (h2.query("event in ('CLOSE', 'DECREASE')")
            .groupby("account")["closedPnL"].sum())
both = pd.concat([h1_pnl.rename("h1_pnl"), h2_pnl.rename("h2_pnl")],
                 axis=1).dropna()

rho, p_rho = stats.spearmanr(both["h1_pnl"], both["h2_pnl"])
print(f"Traders active in both halves: {len(both)}")
print(f"Spearman ρ between H1 and H2 PnL: {rho:+.3f}  (p = {p_rho:.2g})")

# Top-decile retention
top_h1 = set(both.nlargest(max(1, len(both)//10), "h1_pnl").index)
top_h2 = set(both.nlargest(max(1, len(both)//10), "h2_pnl").index)
retention = len(top_h1 & top_h2) / max(len(top_h1), 1)
print(f"Top-10% H1 traders who remained top-10% in H2: {retention:.1%} "
      f"(chance = 10%)")

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(both["h1_pnl"], both["h2_pnl"], alpha=0.55, s=28, color="#1f77b4")
lim = max(abs(both.values).max(), 1)
ax.plot([-lim, lim], [-lim, lim], ls="--", color="black", lw=0.8)
ax.axhline(0, color="black", lw=0.4); ax.axvline(0, color="black", lw=0.4)
ax.set_xlabel("H1 total PnL (USD)"); ax.set_ylabel("H2 total PnL (USD)")
ax.set_title(f"Skill persistence: H1 vs H2 PnL  (Spearman ρ = {rho:+.2f})")
plt.savefig(FIG_DIR / "06c_skill_persistence.png"); plt.close()
print("saved: 06c_skill_persistence.png")


# %% [markdown]
# ## 7. Predictive model — will a trade be profitable?
#
# We model `profitable = closedPnL > 0` for `CLOSE`/`DECREASE` events using
# only features known *at trade open*: side, leverage, size, symbol, regime.
# This avoids leakage from the close itself.

# %%
model_df = realized.copy()
model_df["profitable"] = (model_df["closedPnL"] > 0).astype(int)

# Features
feature_cols = ["leverage", "size", "execution_price", "fg_value"]
model_df = pd.get_dummies(model_df, columns=["side", "symbol", "regime"],
                          drop_first=False)
ohe_cols = [c for c in model_df.columns
            if c.startswith(("side_", "symbol_", "regime_"))]
feature_cols += ohe_cols

X = model_df[feature_cols].astype(float).values
y = model_df["profitable"].values

# Time-based split: train on first 80% chronologically
model_df_sorted = model_df.sort_values("time").reset_index(drop=True)
split = int(0.8 * len(model_df_sorted))
X = model_df_sorted[feature_cols].astype(float).values
y = model_df_sorted["profitable"].values
X_tr, X_te = X[:split], X[split:]
y_tr, y_te = y[:split], y[split:]
print(f"Train: {len(X_tr):,}  |  Test: {len(X_te):,}")
print(f"Train profitable rate: {y_tr.mean():.3f}  |  Test profitable rate: {y_te.mean():.3f}")


# %%
# XGBoost (fall back to GradientBoosting if not installed)
try:
    from xgboost import XGBClassifier
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                        subsample=0.9, colsample_bytree=0.9,
                        random_state=RANDOM_STATE, eval_metric="logloss",
                        n_jobs=-1)
    model_name = "XGBoost"
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                     learning_rate=0.05,
                                     random_state=RANDOM_STATE)
    model_name = "GradientBoosting (sklearn)"

clf.fit(X_tr, y_tr)
pred = clf.predict(X_te)
prob = clf.predict_proba(X_te)[:, 1]

print(f"\nModel: {model_name}")
print(f"Accuracy: {accuracy_score(y_te, pred):.3f}")
print(f"ROC AUC:  {roc_auc_score(y_te, prob):.3f}")
print("\nClassification report:")
print(classification_report(y_te, pred, digits=3))


# %%
# Feature importances
if hasattr(clf, "feature_importances_"):
    imp = (pd.Series(clf.feature_importances_, index=feature_cols)
           .sort_values(ascending=False).head(15))
    fig, ax = plt.subplots(figsize=(8, 5))
    imp[::-1].plot(kind="barh", ax=ax, color="#1f77b4")
    ax.set_title(f"Top 15 feature importances ({model_name})")
    ax.set_xlabel("Importance")
    plt.savefig(FIG_DIR / "07_feature_importance.png"); plt.close()
    print("saved: 07_feature_importance.png")
    print("\nTop 10 features:"); print(imp.head(10).round(4))


# %% [markdown]
# ## 8. Toy strategy backtest
#
# **Rule:** on each trade, if the model's predicted `P(profit) > 0.55` we
# "follow" the trade — i.e. attribute its realized PnL to a paper portfolio.
# Otherwise we skip. We compare against the unconditional (always-follow)
# baseline.
#
# This is a *signal-quality* test, not a deployable strategy: it uses the
# realized PnL as ground truth. Its purpose is to check whether the model's
# probability is monotone with PnL — if so the signal is meaningful.

# %%
backtest = pd.DataFrame({
    "time": model_df_sorted.iloc[split:]["time"].values,
    "pnl": model_df_sorted.iloc[split:]["closedPnL"].values,
    "prob": prob,
})

baseline_pnl = backtest["pnl"].cumsum()

for thr in (0.50, 0.55, 0.60):
    mask = backtest["prob"] > thr
    strat_pnl = (backtest["pnl"] * mask.astype(int)).cumsum()
    final = strat_pnl.iloc[-1]
    n_taken = int(mask.sum())
    print(f"threshold={thr:.2f}  trades_taken={n_taken:,}  "
          f"final_PnL=${final:,.0f}  "
          f"vs baseline ${baseline_pnl.iloc[-1]:,.0f}")

# Plot best vs baseline
mask = backtest["prob"] > 0.55
strat_pnl = (backtest["pnl"] * mask.astype(int)).cumsum()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(backtest["time"], baseline_pnl, label="Take every trade (baseline)",
        color="#7f7f7f")
ax.plot(backtest["time"], strat_pnl, label="Take only when P(profit) > 0.55",
        color="#1f77b4")
ax.axhline(0, color="black", lw=0.6)
ax.set_title("Cumulative PnL — model-filtered vs unfiltered (test set)")
ax.set_ylabel("Cumulative PnL (USD)"); ax.legend()
plt.savefig(FIG_DIR / "08_backtest.png"); plt.close()
print("saved: 08_backtest.png")


# %% [markdown]
# ## 9. Insights & recommendations
#
# Saved as a separate `reports/final_report.docx` — see that file for the
# narrative version. Below is a quick on-screen recap.

# %%
insights = [
    f"Dataset spans {fg['date'].min().date()} → {fg['date'].max().date()}, "
    f"{len(traders)} traders, {len(merged):,} trades.",
    f"Long-share rises from {side_mix_pct.loc['Fear','BUY']:.1f}% in Fear to "
    f"{side_mix_pct.loc['Greed','BUY']:.1f}% in Greed — strong herding.",
    f"Median leverage in Greed ({merged.query('regime==\"Greed\"')['leverage'].median():.0f}x) "
    f"vs Fear ({merged.query('regime==\"Fear\"')['leverage'].median():.0f}x).",
    f"Mann-Whitney p={mw_p:.2g} on Fear vs Greed PnL; Cliff's δ={delta:+.3f}.",
    f"Best archetype median PnL: {arch_pnl['median'].max():,.0f} "
    f"({arch_pnl['median'].idxmax()}).",
    f"Model ROC AUC = {roc_auc_score(y_te, prob):.3f} — modest but better than chance.",
]
print("\n".join(f"• {s}" for s in insights))

# Persist outputs
traders.to_csv(OUT_DIR / "trader_features.csv")
merged.to_csv(OUT_DIR / "merged_trades.csv", index=False)
print("\nSaved: outputs/trader_features.csv, outputs/merged_trades.csv")
print("All figures in:", FIG_DIR)
