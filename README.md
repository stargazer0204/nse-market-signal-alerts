# NSE Market Signal Alerts

End-of-day **volume-spike alerts for NIFTY 50 stocks**, enriched with a **news check (Google News + Gemini)**
and a **move-size forecast**, delivered to **Telegram** every weekday. Runs unattended on GitHub Actions,
logs every prediction, and scores itself against what happened next.

**Live dashboard:** https://nse-market-signal-alerts.streamlit.app/
**Status:** live since 14 Dec 2026 · research project — **not investment advice**

## The question, and the honest answer

> *Can unusual trading volume plus news coverage flag stocks worth watching?*

| Finding | Evidence |
|---|---|
| Volume spikes predict **bigger moves** | next-day move 1.17% vs 0.94% on normal days (+24%, t = 8.1), 600 days × 50 stocks |
| …but **not their direction** | hit rate 47% vs 48% on normal days |
| "Broad" spikes (many more trades) matter more than block deals | +33% vs +16% larger moves |
| A **direction model** found no edge | test AUC 0.51, above 0.5 in only 4 of 9 months → kept in *shadow mode*, never shown |
| A **move-size model** found a modest, consistent edge | test AUC 0.545, above 0.5 in 8 of 9 months; top vs bottom decile: 2.8% vs 1.8% 5-day move |

**In one line: volume tells you *how much* a stock is likely to move, not *which way*.**

## How it works

```mermaid
flowchart LR
    A[NSE bhavcopy<br/>official EOD file] --> B[Clean & adjust<br/>renames, special sessions,<br/>splits/bonuses]
    B --> C[Volume z-score<br/>vs own 20-day baseline]
    C -->|spike| D[Google News<br/>per-day counts]
    D --> E[Gemini<br/>relevance + sentiment<br/>on today's headlines]
    C --> F[Move-size model<br/>logistic regression]
    E --> G[Telegram alert]
    F --> G
    G --> H[CSV log → outcomes<br/>scored 5 days later]
    H --> I[Streamlit dashboard]
```

1. **Data** — NSE's official daily bhavcopy, NIFTY 50, 8 Jul 2024 onward (606 trading days).
2. **Cleaning** — ticker renames joined (ZOMATO→ETERNAL, TATAMOTORS→TMPV, verified via `prev_close`
   continuity); special weekend sessions (Budget days, Diwali Muhurat) included; prices and volumes
   **back-adjusted for 11 splits/bonuses/demerger**, with an automatic detector for new ones.
3. **Volume signal** — z-score of log volume vs the stock's *previous* 20 trading days (no look-ahead).
   Spike = z ≥ 2 (5.1% of stock-days). **Broad** (≥2× normal trades) vs **block-like** (a few huge trades).
   **Market-wide day** flagged when ≥ 8 stocks spike (95th percentile; usually index rebalances).
4. **News** — Google News RSS, one search per day; today vs the previous 5 weekdays (raw counts, deterministic).
5. **Gemini (gemini-3.5-flash-lite, free tier)** — labels each of *today's* headlines *relevant?* and
   *positive / neutral / negative* via a strict JSON schema. Overall sentiment is computed **in code**,
   and only when ≥ 2 relevant headlines exist. **News spike = ratio ≥ 2× AND ≥ 3 relevant headlines.**
6. **Move-size model** — 15 past-only features; probability shown as a decile with the expected move
   measured on unseen months.
7. **Alert + log** — Telegram message (or a heartbeat + health line); every checked stock, plus a
   **random control group of 3 non-spike stocks**, is logged for the forward test.

## Results

### Backtest (600 trading days × 50 stocks, entry at next day's open, vs equal-weighted 50-stock average)

| Group (1-day) | n | Mean abs. excess move | vs normal | t |
|---|---|---|---|---|
| All volume spikes | 1,490 | 1.17% | +24% | 8.1 |
| Broad spikes | 782 | 1.25% | +33% | 7.1 |
| Block-like spikes | 708 | 1.09% | +16% | 4.2 |
| No spike | 27,760 | 0.94% | — | — |

### Models (chronological split with a 5-day embargo; test = Apr–Dec 2026)

| Target | Best model | Test AUC | Months > 0.5 | Decision |
|---|---|---|---|---|
| Beats the market over 5 days | gradient boosting | 0.512 | 4 / 9 | shadow mode (logged, not shown) |
| Among the bigger movers over 5 days | logistic regression | 0.545 | 8 / 9 | shown in alerts |

Expected 5-day move by move-size decile (test months): D1 1.79% → D5 2.21% → D10 2.81%.

### Gemini label check (50 blind-sampled headlines, round 1)

| | Result |
|---|---|
| Relevance | 88% agreement, Cohen's κ = 0.76 — Gemini over-includes round-ups and watch-lists |
| Sentiment | 55% agreement — **all 9 disagreements were Gemini saying "positive"** (optimism bias) |

Compared against an independent second annotation pass (another LLM, reviewed by the author). The prompt was
then given explicit rules for neutral news and round-ups; **round 2 will re-check on fresh headlines.**

### Live forward test
Predictions are logged *before* outcomes exist; outcomes are filled 5 trading days later using the same
formula as the backtest. See the dashboard for current numbers (small sample — early days).

## Engineering decisions worth knowing

- **Detect, verify, encode.** Split/bonus events are found automatically (raw drop > 25%), verified, then
  listed in an auditable table — not silently fixed.
- **LLM for judgement, code for arithmetic.** Gemini's per-headline labels were good; its *summaries* and
  *counts* were not (same input gave baselines of 0.4/day vs ~3.5/day). Counts now come from raw searches;
  aggregation is done in code.
- **Self-healing schedule.** GitHub's scheduler dropped one day and delivered another ~20 hours late, so
  each run now processes *every trading day since go-live that is missing from the log*; a morning run
  catches up missed evenings. Runs are idempotent (safe to repeat).
- **Never fail silently.** Retries with backoff for Google (429), Gemini (503) and network timeouts; an
  honest health line ("news checks 3/4 succeeded"); crashes send ❌ to Telegram; logs are committed even
  if a step fails.
- **Secrets never in code.** Keys live in `.env` locally and GitHub Secrets in the cloud; Telegram errors
  are re-raised without the URL so the bot token can't leak into public logs.

## Known limitations

- End-of-day only — **not real-time**.
- Uses **today's** NIFTY 50 list for all history (survivorship bias; small over 2.5 years).
- Benchmark is an equal-weighted basket of the 50 stocks, not the official cap-weighted index.
- News can't be backtested (no free historical archive) — only forward-tested.
- Google News returns ≤ 100 items per search; ambiguous names (ITC, Trent, BSE) need curated queries.
- t-statistics are optimistic (overlapping 5-day windows; stocks move together on the same day).
- Gemini labels are model judgements with a measured positive bias (being re-validated).
- Models should be re-trained periodically; GitHub's free scheduler can be late or skip runs.
- 14 Dec 2026 was missed by the scheduler and filled by the catch-up logic on 16 Dec (`logged_at` shows this).

## Run it yourself

```powershell
git clone https://github.com/stargazer0204/nse-market-signal-alerts.git
cd nse-market-signal-alerts
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env      # add GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
```

| Command | What it does |
|---|---|
| `python -m src.nse_data` | Download / cache NSE history for NIFTY 50 |
| `python -m src.corporate_actions` | Back-adjust for splits/bonuses, run the detector |
| `python -m src.volume_signal` | Volume z-scores, broad vs block-like spikes |
| `python -m src.backtest` | Event-study backtest |
| `python -m src.features` / `python -m src.train --target big_move_5d` | Features + model training |
| `python -m src.main --dry-run` | Full daily pipeline, print only |
| `python -m src.validate_gemini --sample` / `--score` | Blind check of Gemini's labels |
| `streamlit run streamlit_app.py` | Dashboard |

## Project structure

```
src/
  nse_data.py          NSE download + cache (incl. weekend sessions, renames)
  corporate_actions.py split/bonus/demerger adjustment + detector
  volume_signal.py     rolling log-volume z-score, broad vs block-like
  backtest.py          event study
  news.py              Google News per-day counts, query overrides, retries
  sentiment.py         Gemini relevance + sentiment (structured output)
  features.py          15 past-only features + targets
  train.py             chronological split, baselines, AUC, decile calibration
  predict.py           scores a day with the saved models
  evaluate.py          forward-test scoring of matured alerts
  telegram_alert.py    message formatting (HTML-escaped) + sending
  main.py              daily pipeline: catch-up, control group, logging
  validate_gemini.py   blind label check
models/                trained models (.joblib)
reports/               backtest, model and validation results
data/alerts/           live alert log, headlines, outcomes (forward-test evidence)
notebooks/             data-quality and news-query checks
.github/workflows/     daily schedule (GitHub Actions)
```