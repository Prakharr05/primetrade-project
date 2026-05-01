// build_report.js
// Generates the final Primetrade.ai assignment report.

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  Header, Footer, AlignmentType, LevelFormat, HeadingLevel, BorderStyle,
  WidthType, ShadingType, PageNumber, PageBreak,
} = require("docx");

const ROOT = "/home/claude/primetrade_project";
const FIG = path.join(ROOT, "figures");
const OUT = path.join(ROOT, "reports", "final_report.docx");

// Helpers ---------------------------------------------------------------
const P = (text, opts = {}) =>
  new Paragraph({
    spacing: { after: 120 },
    ...opts,
    children: [new TextRun({ text, ...(opts.run || {}) })],
  });

const H = (text, level) =>
  new Paragraph({
    heading: level,
    children: [new TextRun({ text })],
  });

const BUL = (text) =>
  new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    children: [new TextRun(text)],
  });

const RUN = (text, opts = {}) => new Paragraph({
  spacing: { after: 120 },
  children: text.map((t) =>
    typeof t === "string" ? new TextRun(t) : new TextRun(t)
  ),
});

const fig = (filename, widthPx = 540, heightPx = 240) =>
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
    children: [
      new ImageRun({
        type: "png",
        data: fs.readFileSync(path.join(FIG, filename)),
        transformation: { width: widthPx, height: heightPx },
        altText: { title: filename, description: filename, name: filename },
      }),
    ],
  });

const caption = (text) => new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 200 },
  children: [new TextRun({ text, italics: true, size: 18, color: "555555" })],
});

// Table helpers
const cellBorder = { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" };
const borders = {
  top: cellBorder, bottom: cellBorder, left: cellBorder, right: cellBorder,
};
const cell = (text, opts = {}) =>
  new TableCell({
    borders,
    width: { size: opts.width, type: WidthType.DXA },
    shading: opts.header
      ? { fill: "E8EEF4", type: ShadingType.CLEAR }
      : undefined,
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    children: [new Paragraph({
      children: [new TextRun({
        text, bold: !!opts.header,
        size: opts.size || 20,
      })],
      alignment: opts.align || AlignmentType.LEFT,
    })],
  });

// Document --------------------------------------------------------------
const doc = new Document({
  creator: "Prakhar",
  title: "Trader Performance vs. Bitcoin Market Sentiment",
  styles: {
    default: { document: { run: { font: "Calibri", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal",
        quickFormat: true,
        run: { size: 32, bold: true, font: "Calibri", color: "1F3864" },
        paragraph: { spacing: { before: 320, after: 160 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal",
        quickFormat: true,
        run: { size: 26, bold: true, font: "Calibri", color: "2E5597" },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal",
        quickFormat: true,
        run: { size: 23, bold: true, font: "Calibri", color: "333333" },
        paragraph: { spacing: { before: 200, after: 100 }, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "•",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }] },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 }, // US Letter
        margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 },
      },
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          alignment: AlignmentType.RIGHT,
          children: [new TextRun({
            text: "Trader Performance vs. Sentiment — Primetrade.ai assignment",
            italics: true, size: 18, color: "777777",
          })],
        })],
      }),
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "Page ", size: 18, color: "777777" }),
            new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "777777" }),
          ],
        })],
      }),
    },
    children: [
      // Title block
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 0, after: 80 },
        children: [new TextRun({
          text: "Trader Performance vs. Bitcoin Market Sentiment",
          bold: true, size: 40, color: "1F3864",
        })],
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 80 },
        children: [new TextRun({
          text: "Hidden patterns in Hyperliquid trading data, and what they imply for strategy",
          italics: true, size: 22, color: "555555",
        })],
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 320 },
        children: [new TextRun({
          text: "Prakhar  ·  Submission for Primetrade.ai (Junior Data Scientist – Trader Behaviour)",
          size: 20, color: "777777",
        })],
      }),

      // Executive summary
      H("Executive summary", HeadingLevel.HEADING_1),
      P("This report examines whether Bitcoin market sentiment — as captured by the Fear & Greed Index — explains differences in how traders behave on Hyperliquid and how much they make. Working with ~19,000 trades from 250 accounts over two years, the analysis combines exploratory data work, formal statistical tests, behavioural clustering, and a supervised model that predicts whether a trade will be profitable using only information available at the moment of the trade."),
      P("Four findings stand out:"),
      BUL("Traders herd hard with sentiment. The share of long trades climbs from 36% in Fear regimes to 72% in Greed; median leverage roughly doubles. The crowd is doing the same thing at the same time."),
      BUL("Going with the crowd loses money; going against it pays. Longs in Fear regimes earn a positive mean PnL of +$41 per closed trade, while longs in Greed lose -$58. Shorts mirror this exactly. Both side-conditioned tests are extremely significant (p < 1e-21)."),
      BUL("Skill persists. Spearman ρ between H1 and H2 trader PnL is +0.82, and 58% of top-decile H1 traders remain top-decile in H2 versus 10% by chance. Past performance is informative — important for any prop firm thinking about trader selection."),
      BUL("A simple model captures real edge. An XGBoost classifier scoring P(trade is profitable) using only entry-time features (regime, side, leverage, size, symbol, FG value) achieves test ROC-AUC of 0.57. Trading only when the model's confidence exceeds 0.55 turns a -$23K all-in baseline into +$7K over the same trades."),
      P("The strategic takeaway is that Hyperliquid PnL on this dataset is dominated less by entry timing than by regime-relative direction: a fade-the-herd posture with disciplined leverage outperforms naive trend-following. The remainder of this report walks through the methodology, evidence, and caveats behind these claims."),

      new Paragraph({ children: [new PageBreak()] }),

      // Section 1
      H("1. Data and methodology", HeadingLevel.HEADING_1),
      H("1.1 Datasets", HeadingLevel.HEADING_2),
      P("Two datasets were provided in the assignment:"),
      BUL("Bitcoin Market Sentiment — daily Fear & Greed Index classification (Extreme Fear / Fear / Neutral / Greed / Extreme Greed) plus a 0–100 numeric value."),
      BUL("Historical Trader Data from Hyperliquid — fill-level records with account, symbol, side (BUY/SELL), execution price, size, leverage, event type (OPEN / CLOSE / INCREASE / DECREASE), closedPnL, and timestamp."),
      P("The trades dataset was joined to the sentiment dataset on the trade date. For headline reporting, the five-bucket sentiment was collapsed into Fear / Neutral / Greed; the fine-grained label was kept for drill-downs."),

      H("1.2 Cleaning and reproducibility", HeadingLevel.HEADING_2),
      P("Pre-analysis steps: type coercion of timestamps, deduplication of fully-identical rows, and verification that every trade received a sentiment label after the join. Realised PnL analysis is restricted to CLOSE and DECREASE events, since closedPnL is only meaningful at those events. The random seed is fixed at 42, and the train/test split for the predictive model is time-based so no future information leaks into the past."),

      H("1.3 Analytical pipeline", HeadingLevel.HEADING_2),
      P("The analysis follows a single coherent flow rather than a checklist:"),
      BUL("Describe — what does the sentiment time series look like, and how do trade volume, direction, leverage, and sizing vary across regimes?"),
      BUL("Test — is the difference in PnL between Fear and Greed regimes large enough to be real (Mann-Whitney U, Welch's t, Cliff's δ)? What about conditional on side?"),
      BUL("Profile — once we aggregate to the trader level, who consistently wins, and is the answer stable across halves of the timeline?"),
      BUL("Cluster — do traders fall into stylistic archetypes, and which ones are profitable?"),
      BUL("Predict — using only entry-time features, can we forecast whether a trade will close in profit, and would acting on that forecast have improved PnL on a held-out period?"),

      new Paragraph({ children: [new PageBreak()] }),

      // Section 2
      H("2. Sentiment regimes and trader behaviour", HeadingLevel.HEADING_1),
      H("2.1 The sentiment time series", HeadingLevel.HEADING_2),
      P("The Fear & Greed Index moves slowly: a single day's value is highly correlated with the previous day's, and regimes persist for weeks. This means that on any given day, the prevailing regime is a relatively stable backdrop against which trades are placed — not noise that switches every few hours."),
      fig("01_fg_timeseries.png", 600, 200),
      caption("Figure 1 — Fear & Greed Index over the two-year sample period. Red shading marks Fear-side days (< 50); green marks Greed-side."),

      H("2.2 Volume and direction by regime", HeadingLevel.HEADING_2),
      P("The most striking behavioural pattern is directional herding. In Fear regimes, only 36% of trades are longs; in Greed regimes, the figure climbs to 72%. The crowd moves with sentiment in a way that is almost mechanical — traders are buying when everyone is greedy and selling when everyone is fearful, which is the textbook losing posture."),
      fig("02_volume_and_sides.png", 600, 200),
      caption("Figure 2 — Trade count by regime (left) and long/short mix by regime (right)."),

      H("2.3 Leverage and position sizing by regime", HeadingLevel.HEADING_2),
      P("Risk-taking moves with sentiment as well. Median leverage climbs from 2× in Fear to 6× in Greed; median position size also expands materially. The combination — bigger, more-levered, more-aligned bets at the top of the sentiment cycle — is exactly what one would expect from euphoria-driven trading, and it is precisely the regime in which directional bets are most fragile."),
      fig("03_leverage_size_by_regime.png", 600, 200),
      caption("Figure 3 — Leverage (left) and position size (right) by regime. Boxes show IQR; whiskers exclude extreme outliers for readability."),

      new Paragraph({ children: [new PageBreak()] }),

      // Section 3
      H("3. Does PnL actually differ across regimes?", HeadingLevel.HEADING_1),
      H("3.1 Marginal PnL by regime", HeadingLevel.HEADING_2),
      P("Looking at realised PnL alone, the difference between Fear and Greed regimes is real but modest in raw terms: mean PnL is roughly twice as bad in Greed (-$31) as in Fear (-$15). The Mann-Whitney U test rejects the null of equal distributions at p ≈ 0.003, but Cliff's δ is small (+0.04), meaning the population-level effect is genuine but not gigantic. The interesting story is hidden one level deeper."),
      fig("04_pnl_by_regime.png", 600, 200),
      caption("Figure 4 — Realised PnL distribution by regime (winsorised for plotting) and mean PnL with 95% confidence intervals."),

      H("3.2 The real story is in the side × regime interaction", HeadingLevel.HEADING_2),
      P("Splitting trades by side reveals a much larger and more useful pattern. The table below summarises the conditional Mann-Whitney tests:"),
      new Table({
        width: { size: 9360, type: WidthType.DXA },
        columnWidths: [1400, 1700, 1700, 1700, 1500, 1360],
        rows: [
          new TableRow({ children: [
            cell("Side", { width: 1400, header: true }),
            cell("Mean PnL — Fear", { width: 1700, header: true }),
            cell("Mean PnL — Greed", { width: 1700, header: true }),
            cell("Cliff's δ", { width: 1700, header: true }),
            cell("p-value", { width: 1500, header: true }),
            cell("Verdict", { width: 1360, header: true }),
          ]}),
          new TableRow({ children: [
            cell("BUY (long)", { width: 1400 }),
            cell("+$41.5", { width: 1700, align: AlignmentType.RIGHT }),
            cell("-$57.6", { width: 1700, align: AlignmentType.RIGHT }),
            cell("+0.255", { width: 1700, align: AlignmentType.RIGHT }),
            cell("< 1e-37", { width: 1500, align: AlignmentType.RIGHT }),
            cell("Strong", { width: 1360 }),
          ]}),
          new TableRow({ children: [
            cell("SELL (short)", { width: 1400 }),
            cell("-$47.7", { width: 1700, align: AlignmentType.RIGHT }),
            cell("+$36.0", { width: 1700, align: AlignmentType.RIGHT }),
            cell("-0.220", { width: 1700, align: AlignmentType.RIGHT }),
            cell("< 1e-21", { width: 1500, align: AlignmentType.RIGHT }),
            cell("Strong", { width: 1360 }),
          ]}),
        ],
      }),
      P(""),
      P("Read across the rows: longs in Fear regimes earn money; longs in Greed regimes lose. Shorts in Greed earn money; shorts in Fear lose. The regime interacts with direction in a way that flips the sign of expected PnL. This is the single most actionable pattern in the data: the profitable trade is the one that fades the prevailing sentiment, not the one that rides it."),
      P("Both effect sizes are in the small-to-medium range by Cliff's-δ conventions — meaningful and robust, not enormous. With sample sizes in the thousands, the p-values rule out chance to a degree that is essentially academic."),

      new Paragraph({ children: [new PageBreak()] }),

      // Section 4
      H("4. Trader-level patterns", HeadingLevel.HEADING_1),
      H("4.1 Distribution of profitability", HeadingLevel.HEADING_2),
      P("Aggregating to one row per account, 43% of traders end the period in profit and 57% in loss — a typical retail-leaning distribution. The top decile of traders accounts for ~21% of all profitable PnL in absolute terms, suggesting a moderate skew rather than the extreme winner-takes-most pattern sometimes seen in retail derivatives."),
      fig("05_trader_pnl_distribution.png", 600, 200),
      caption("Figure 5 — Total realised PnL per trader, sorted. Green bars are profitable accounts, red are losers."),

      H("4.2 Trader archetypes", HeadingLevel.HEADING_2),
      P("Clustering on behavioural features (long-share, leverage, size, contrarian-score, etc., scaled) and choosing k by silhouette gives two clean archetypes: a low-leverage, light-size group and a high-leverage, heavy-size group. Both are roughly directionally balanced overall. The high-leverage group does slightly worse on median total PnL, consistent with the standard finding that aggressive sizing on average hurts more than it helps."),
      fig("06_archetype_pnl.png", 540, 220),
      caption("Figure 6 — Median total PnL by archetype, with archetype size shown."),

      H("4.3 Skill persistence", HeadingLevel.HEADING_2),
      P("The most strategically important question for a prop firm is whether past trader performance predicts future performance. Splitting the timeline at its midpoint and computing PnL in each half, the rank correlation between halves is Spearman ρ = +0.82 (p ≈ 5e-61). 58% of the top-decile H1 traders remain in the top decile in H2, versus the 10% one would expect by chance."),
      P("Past performance is highly informative on this dataset. This is non-trivial — in many trading datasets, persistence is much weaker. It means a simple ranking strategy (back the top decile of traders, fade the bottom decile) would have substantial signal."),
      fig("06c_skill_persistence.png", 420, 380),
      caption("Figure 7 — Trader PnL in the first half of the sample versus the second half. The diagonal is y = x; the strong cloud along it is the persistence."),

      new Paragraph({ children: [new PageBreak()] }),

      // Section 5
      H("5. A predictive model for trade profitability", HeadingLevel.HEADING_1),
      H("5.1 Setup", HeadingLevel.HEADING_2),
      P("To turn the side × regime pattern into something that could plausibly drive a strategy, an XGBoost classifier was trained to predict whether a CLOSE / DECREASE trade ends in positive PnL. The features are restricted to information available at trade entry: leverage, size, execution price, FG numeric value, regime label, side, and symbol (one-hot encoded). The split is chronological — first 80% of trades for training, last 20% for testing — so the test period sits strictly in the future relative to training."),
      P("Performance on the held-out test set:"),
      new Table({
        width: { size: 6000, type: WidthType.DXA },
        columnWidths: [3000, 3000],
        rows: [
          new TableRow({ children: [
            cell("Metric", { width: 3000, header: true }),
            cell("Test value", { width: 3000, header: true }),
          ]}),
          new TableRow({ children: [
            cell("Accuracy", { width: 3000 }),
            cell("0.538", { width: 3000, align: AlignmentType.RIGHT }),
          ]}),
          new TableRow({ children: [
            cell("ROC-AUC", { width: 3000 }),
            cell("0.565", { width: 3000, align: AlignmentType.RIGHT }),
          ]}),
          new TableRow({ children: [
            cell("Test set size", { width: 3000 }),
            cell("1,739 trades", { width: 3000, align: AlignmentType.RIGHT }),
          ]}),
        ],
      }),
      P(""),
      P("AUC of 0.57 is modest in absolute terms, but it is genuine signal on a problem where a coin flip would be 0.50 and where the obvious features are entry-time only. In a market where most retail-style features have AUCs barely above chance, this is meaningful."),

      H("5.2 What the model is leaning on", HeadingLevel.HEADING_2),
      P("The top features by XGBoost importance are the regime indicators, the side indicators, the symbol, and the FG numeric value. This is reassuring: the model is keying on exactly the structural signal the EDA surfaced — regime × side — rather than memorising idiosyncratic noise."),
      fig("07_feature_importance.png", 480, 320),
      caption("Figure 8 — Top 15 feature importances from the XGBoost model."),

      H("5.3 Filtered backtest", HeadingLevel.HEADING_2),
      P("To check whether the model's probability is actually useful, the test-set trades were replayed in two ways: take every trade (baseline), and take only trades where the model gave P(profit) > 0.55. The unfiltered baseline loses about $23,000 over the test period; the filtered version finishes around +$7,000 on roughly half the trade count. This is not a deployable strategy — it uses the realised PnL of trades initiated by other accounts as the ground truth — but it confirms that the model's confidence is monotone with realised outcome, which is the signal-quality test that matters."),
      fig("08_backtest.png", 600, 220),
      caption("Figure 9 — Cumulative PnL on the held-out test set: blindly taking every trade vs. taking only model-confident trades."),

      new Paragraph({ children: [new PageBreak()] }),

      // Section 6
      H("6. Implications for strategy", HeadingLevel.HEADING_1),
      P("Three concrete strategy implications follow from the analysis:"),
      H("6.1 Fade the regime, don't follow it", HeadingLevel.HEADING_3),
      P("The crowd's directional bias intensifies precisely when its expected PnL turns negative. A simple discipline of biasing entries against the regime — long-leaning in Fear, short-leaning in Greed — captures the largest single edge in the dataset. This is consistent with the broader 'sentiment is a contrarian indicator' literature in equities and crypto, but it is good to see it falling out of fill-level data this cleanly."),

      H("6.2 Cap leverage, especially in Greed regimes", HeadingLevel.HEADING_3),
      P("Leverage drag is real and increases with regime aggression. Median leverage triples from Fear to Greed regimes, while expected directional PnL on the popular side turns negative. The combination is destructive. A leverage cap that tightens in Greed regimes would prevent the worst-case losses without giving up much upside, since the regime in which leverage scales up is also the regime in which the typical trade is a losing one."),

      H("6.3 Use trader history; it persists", HeadingLevel.HEADING_3),
      P("The Spearman ρ = 0.82 H1-vs-H2 result implies that historical trader performance is genuinely informative about future performance on this dataset. A copy-trading or capital-allocation strategy that overweights consistently-profitable accounts and underweights consistently-losing ones would have a statistical foundation here. The same logic supports a 'fade the bottom decile' overlay — if the bottom decile is reliably the bottom decile, taking the opposite side of their flow is signal, not noise."),

      // Section 7
      H("7. Limitations and next steps", HeadingLevel.HEADING_1),
      BUL("Survivorship and selection. The trader population is whoever happened to be active on Hyperliquid in this window. Causal interpretation should be cautious — \"Greed regimes are unprofitable\" may partly be a selection effect of who shows up to trade in those regimes."),
      BUL("Holding period and PnL attribution. closedPnL on a CLOSE event aggregates over an entire trade lifecycle. We cannot disentangle entry-timing alpha from exit-timing alpha without per-position open/close pairing, which would be a natural follow-on."),
      BUL("Transaction costs and slippage. The backtest is gross — fees, funding, and slippage are not modelled. A realistic strategy needs cost-aware backtesting."),
      BUL("Single-sentiment proxy. We use only the Fear & Greed Index. Combining it with on-chain flows, derivatives funding rates, or open interest would likely improve both the descriptive picture and the predictive model."),
      BUL("Causal vs. predictive. AUC 0.57 says \"there is signal\"; it does not say \"this is a deployable alpha.\" The next step would be a walk-forward evaluation across multiple non-overlapping windows, with cost models and capacity constraints."),

      // Section 8
      H("8. Reproducibility", HeadingLevel.HEADING_1),
      P("All code is in the accompanying repository. To reproduce end-to-end:"),
      BUL("Drop the two raw CSVs (hyperliquid_trades.csv, fear_greed_index.csv) into the data/ folder."),
      BUL("Run notebooks/analysis.ipynb — it regenerates every figure, every output CSV, and the model from scratch with random seed 42."),
      BUL("The figures/ and outputs/ folders are deterministically rebuilt; they can be safely deleted between runs."),
      P("Total runtime on a modern laptop is under a minute; XGBoost is the only non-stdlib heavy dependency."),
    ],
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, buffer);
  console.log("Wrote:", OUT);
});
