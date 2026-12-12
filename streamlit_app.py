"""Dashboard: live alert history (forward test) + 600-day backtest."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ALERTS = Path("data/alerts/alerts_log.csv")
BACKTEST = Path("reports/backtest_summary.csv")
OUTCOMES = Path("data/alerts/outcomes.csv")

st.set_page_config(page_title="NSE Signal Alerts", page_icon="📊", layout="wide")
st.title("📊 NSE Market Signal Alerts")
st.caption("NIFTY 50 · end-of-day volume spikes + news check (Google News + Gemini) · "
           "research project, not investment advice")


@st.cache_data(ttl=3600)          # re-read the file at most once an hour
def load_alerts() -> pd.DataFrame:
    if not ALERTS.exists():
        return pd.DataFrame()
    return pd.read_csv(ALERTS, parse_dates=["date"])


alerts = load_alerts()
if alerts.empty:
    st.info("No alerts logged yet - the bot runs every weekday at ~19:45 IST.")
    st.stop()

spikes = alerts[alerts["group"] == "spike"]
control = alerts[alerts["group"] == "control"]

# ---- 1. Headline numbers ------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Trading days logged", alerts["date"].nunique())
c2.metric("Volume spikes", len(spikes))
c3.metric("…with a news spike ⭐", int(spikes["news_spike"].sum()))
c4.metric("Control stocks checked", len(control))

# ---- 2. Recent alerts ---------------------------------------------------
st.subheader("Recent alerts")
groups = st.multiselect("Show", ["spike", "control"], default=["spike"])
view = (alerts[alerts["group"].isin(groups)]
        .sort_values(["date", "vol_z"], ascending=[False, False]))
st.dataframe(
    view[["date", "group", "symbol", "vol_ratio", "spike_type", "ret", "news_ratio",
          "relevant_today", "news_spike", "overall_today", "reason"]],
    hide_index=True,
    column_config={
        "date": st.column_config.DateColumn("Date"),
        "vol_ratio": st.column_config.NumberColumn("Volume ×", format="%.1f"),
        "ret": st.column_config.NumberColumn("Price %", format="percent"),
        "news_ratio": st.column_config.NumberColumn("News ×", format="%.2f"),
        "relevant_today": st.column_config.NumberColumn("About company", format="%.0f"),
        "news_spike": st.column_config.CheckboxColumn("⭐"),
        "overall_today": "Sentiment",
        "reason": "Gemini's reason",
    },
)

# ---- 3. Spikes per day --------------------------------------------------
st.subheader("Volume spikes per day")
st.caption("A tall bar where many stocks spike together usually means an index rebalance, not company news.")
all_days = pd.Index(sorted(alerts["date"].dt.date.unique()), name="date")
per_day = (spikes.groupby(spikes["date"].dt.date).size()
           .reindex(all_days, fill_value=0))          # days with no spikes show as 0
per_day.index = per_day.index.astype(str)             # dates as labels -> proper bars
st.bar_chart(per_day.rename("spikes"))

# ---- 4. Spike vs control (early forward test) ---------------------------
st.subheader("Spike stocks vs random control stocks")
compare = (alerts.groupby("group")[["news_ratio", "relevant_today", "net_sentiment"]]
           .mean().round(2))
compare["n"] = alerts.groupby("group").size()
st.dataframe(compare)
st.caption(f"Early forward test: {alerts['date'].nunique()} trading day(s) so far - far too few "
           "to conclude anything. The question it will answer: do volume-spike stocks really have "
           "more company news than randomly chosen stocks?")

# ---- Live results (forward test) ----------------------------------------
st.subheader("Live results (forward test)")
out = pd.read_csv(OUTCOMES, parse_dates=["date"]) if OUTCOMES.exists() else pd.DataFrame()
scored = alerts.merge(out, on=["date", "symbol"], how="inner") if not out.empty else pd.DataFrame()
if scored.empty:
    st.info("Outcomes appear about 5 trading days after each alert - the first ones around mid-December.")
else:
    scored["bucket"] = np.select(
        [scored["group"].eq("control"), scored["news_spike"].astype(bool)],
        ["control (random)", "⭐ volume + news"],
        default="volume only",
    )
    table = scored.groupby("bucket").agg(
        n=("symbol", "size"),
        avg_move_size_1d=("exc_1d", lambda x: x.abs().mean() * 100),
        avg_excess_5d=("exc_5d", lambda x: x.mean() * 100),
    ).round(2)
    st.dataframe(table)

    called = scored[scored["overall_today"].isin(["positive", "negative"])]
    if len(called):
        predicted = np.where(called["overall_today"].eq("positive"), 1, -1)
        hit = (np.sign(called["exc_5d"]) == predicted).mean()
        st.metric("Gemini sentiment called the 5-day direction", f"{hit:.0%}",
                  help=f"{len(called)} alerts with a positive/negative call. 50% = coin flip.")
    st.caption(f"{len(scored)} alert(s) scored so far. Same return definition as the backtest "
               "(next day's open, minus the 50-stock average). Small samples are noisy.")

# ---- 5. Backtest --------------------------------------------------------
st.subheader("Backtest: 600 trading days × 50 stocks")
if BACKTEST.exists():
    st.dataframe(pd.read_csv(BACKTEST).round(2).fillna(""), hide_index=True)
    st.caption("Volume spikes were followed by larger moves (size), but showed no directional edge. "
               "Returns measured from the next day's open vs an equal-weighted basket of the 50 stocks.")