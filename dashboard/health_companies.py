"""Top 20 US Health Companies - live data via Yahoo Finance.

Yahoo Finance exposes price history (the "chart" endpoint, used by yf.download) and
live quote metadata (the "quote"/fast_info endpoint, used for market cap) through two
DIFFERENT backend endpoints with different anti-bot enforcement. On many cloud-hosted
IPs the quote endpoint returns empty data silently while the chart endpoint keeps
working fine - so market cap here is computed as live_price x shares_outstanding,
using the static share-count estimate below, UNLESS the live quote endpoint happens
to be reachable, in which case its live market cap overrides the estimate.
"""
import logging

import streamlit as st
import yfinance as yf
import pandas as pd

# Candidate universe of large-cap, US-listed healthcare companies spanning pharma,
# biotech, medtech, insurers, and providers. "Top 20" is intentionally NOT a hardcoded
# list - every name below gets a live market-cap lookup, and whichever 20 currently
# rank highest are shown. That way the ranking reflects today's market instead of
# going stale the moment one company's market cap overtakes another's.
#
# Share counts are approximate (~early 2026) and drift slowly via buybacks/issuance -
# update periodically; they only need to be roughly right, since price (the part that
# actually needs to be live) always comes from the endpoint that's reliably reachable.
HEALTH_TICKER_UNIVERSE = {
    # ticker: (display name, subsector, approx. shares outstanding in billions)
    "UNH":  ("UnitedHealth Group", "Managed Care", 0.92),
    "JNJ":  ("Johnson & Johnson", "Pharmaceuticals", 2.39),
    "LLY":  ("Eli Lilly and Co.", "Pharmaceuticals", 0.90),
    "ABBV": ("AbbVie", "Pharmaceuticals", 1.76),
    "MRK":  ("Merck & Co.", "Pharmaceuticals", 2.47),
    "PFE":  ("Pfizer", "Pharmaceuticals", 5.58),
    "TMO":  ("Thermo Fisher Scientific", "Life Sciences Tools", 0.38),
    "DHR":  ("Danaher", "Life Sciences Tools", 0.71),
    "ABT":  ("Abbott Laboratories", "Medical Devices", 1.73),
    "ISRG": ("Intuitive Surgical", "Medical Devices", 0.35),
    "BSX":  ("Boston Scientific", "Medical Devices", 1.46),
    "SYK":  ("Stryker", "Medical Devices", 0.38),
    "MDT":  ("Medtronic", "Medical Devices", 1.28),
    "EW":   ("Edwards Lifesciences", "Medical Devices", 0.60),
    "ELV":  ("Elevance Health", "Managed Care", 0.22),
    "CI":   ("The Cigna Group", "Managed Care", 0.29),
    "HUM":  ("Humana", "Managed Care", 0.125),
    "CVS":  ("CVS Health", "Healthcare Services", 1.26),
    "HCA":  ("HCA Healthcare", "Healthcare Services", 0.235),
    "MCK":  ("McKesson", "Healthcare Services", 0.125),
    "REGN": ("Regeneron Pharmaceuticals", "Biotechnology", 0.10),
    "VRTX": ("Vertex Pharmaceuticals", "Biotechnology", 0.255),
    "GILD": ("Gilead Sciences", "Biotechnology", 1.24),
    "AMGN": ("Amgen", "Biotechnology", 0.54),
    "ZTS":  ("Zoetis", "Animal Health", 0.45),
}


@st.cache_data(ttl=900, show_spinner=False)
def fetch_health_companies():
    """Fetches live price data for the healthcare ticker universe above and ranks by
    market cap, returning the top 20. Each row also carries its own 1-month
    closing-price series so the table can render an inline sparkline per company.
    Cached for 15 minutes - the Refresh button clears this cache to force a re-fetch.

    Price, day-change %, and 52-week range all come from ONE batched call to Yahoo's
    chart/history endpoint (the endpoint that's actually reliable on cloud-hosted IPs).
    Market cap defaults to live_price x static-shares-outstanding, then gets upgraded
    to a live figure if a single, no-retry attempt at the quote/fast_info endpoint
    happens to succeed - that endpoint is the one that silently returns empty data on
    many cloud IPs, so we don't retry it; retrying a systemic block just wastes time.

    Returns (df, errors, estimated): `errors` is a {ticker: reason} dict for tickers
    dropped entirely; `estimated` is the set of tickers using the static-shares
    fallback instead of a live market cap.
    """
    tickers = list(HEALTH_TICKER_UNIVERSE.keys())
    errors = {}
    estimated = set()

    # One batched call for a year of daily closes - gives us price, day-change, AND a
    # real 52-week range from a single request, instead of one call per metric.
    try:
        history = yf.download(tickers, period="1y", interval="1d", group_by="ticker",
                               auto_adjust=True, progress=False, threads=True)
    except Exception as e:
        logging.warning(f"Batched price history fetch failed: {e}")
        return pd.DataFrame(), {"_history_": f"{type(e).__name__}: {e}"}, estimated

    rows = []
    for symbol, (name, subsector, shares_outstanding_b) in HEALTH_TICKER_UNIVERSE.items():
        try:
            closes = history[symbol]["Close"].dropna()
            if closes.empty:
                errors[symbol] = "No price history returned for this ticker."
                continue

            last_price = float(closes.iloc[-1])
            prev_close = float(closes.iloc[-2]) if len(closes) > 1 else last_price
            day_change_pct = ((last_price - prev_close) / prev_close * 100) if prev_close else 0.0
            year_high = float(closes.max())
            year_low = float(closes.min())
            sparkline = closes.tail(21).round(2).tolist()  # ~1 trading month

            # Opportunistic, single-attempt, no-retry live market cap. A failure here
            # is systemic (see module docstring above), not transient, so retrying
            # would just add latency without improving the odds.
            market_cap = None
            try:
                live_cap = yf.Ticker(symbol).fast_info.get("market_cap")
                if live_cap:
                    market_cap = float(live_cap)
            except Exception:
                pass
            if market_cap is None:
                market_cap = last_price * shares_outstanding_b * 1e9
                estimated.add(symbol)

            rows.append({
                "Ticker": symbol,
                "Company": name,
                "Subsector": subsector,
                "Price ($)": round(last_price, 2),
                "Day Δ (%)": round(day_change_pct, 2),
                "Market Cap ($B)": round(market_cap / 1e9, 2),
                "52w Range": f"${year_low:.0f}–${year_high:.0f}",
                "1M Price Trend": sparkline,
            })
        except Exception as e:
            errors[symbol] = f"{type(e).__name__}: {e}"
            logging.warning(f"Skipping {symbol}, fetch failed: {e}")
            continue

    df = pd.DataFrame(rows)
    if df.empty:
        return df, errors, estimated

    df = df.sort_values("Market Cap ($B)", ascending=False).head(20).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df, errors, estimated
