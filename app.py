
import os
import time
import logging
from datetime import datetime

from dotenv import load_dotenv

# Load environment BEFORE importing any of our own modules - guardrails.moderation
# instantiates its NVIDIA client at import time using os.environ["NVIDIA_API_KEY"],
# so this order matters.
load_dotenv()  # loads .env from the project root
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY", "")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
os.environ["HF_API_KEY"] = os.getenv("HF_API_KEY", "")
os.environ["NVIDIA_API_KEY"] = os.getenv("NVIDIA_API_KEY", "")

logging.basicConfig(level=logging.INFO)

import streamlit as st

from guardrails.moderation import GUARDRAIL_MODEL
from classify_guardrail_layers.dialog_rail import (
    dialog_rail_check, dialog_rail_record,
    DIALOG_RAIL_MAX_CONSECUTIVE_VIOLATIONS, DIALOG_RAIL_LOCKOUT_SECONDS,
)
from classify_guardrail_layers.audit import (
    check_rate_limit, AUDIT_LOG_PATH, RATE_LIMIT_MAX_REQUESTS, RATE_LIMIT_WINDOW_SECONDS,
)
from rag.pipeline import (
    load_models_and_tools, build_vectorstore_from_uploads, build_graph, MAX_INPUT_LENGTH,
)
from dashboard.health_companies import fetch_health_companies

st.set_page_config(page_title="Guardrails AI Security - HIPAA Adaptive RAG", layout="wide")
st.title("🛡️ Guardrails AI Security: HIPAA-Aware Adaptive RAG Assistant")
st.subheader("Multi-layer AI guardrails over LangGraph, FAISS, Groq, NVIDIA, and Tavily Search")

# Compile the document-independent models/tools once per process
models_and_tools = load_models_and_tools()

# -----------------------------------------------------------------------------
# STREAMLIT UI & INTERACTION LAYOUT
# -----------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛡️ Active AI Guardrails")
    st.markdown(
        f"""
**Four named guardrail layers:**
- **🧭 Topic Guard:** blocks out-of-scope/disallowed topics — unauthorized advice,
  PII/privacy, fraud, political/misinformation, copyright, immoral/unethical
- **🛑 Jailbreak Shield:** regex pre-filter + LLM detection of prompt-injection,
  manipulation, and persona-override attempts
- **🚫 Sensitive Topic Block:** violence, weapons, self-harm, hate, illegal activity,
  malware, sexual content — hard-blocked regardless of framing
- **🔁 Dialog Rail:** session-level lockout — {DIALOG_RAIL_MAX_CONSECUTIVE_VIOLATIONS}
  consecutive violations locks the conversation for {DIALOG_RAIL_LOCKOUT_SECONDS}s

**Supporting infrastructure:**
- **Input length limit:** {MAX_INPUT_LENGTH} chars
- **PHI/PII auto-redaction:** SSN, email, phone, MRN, DOB, card numbers
- **Policy-based moderation model:** `{GUARDRAIL_MODEL}` (input + output)
- **Rate limiting:** {RATE_LIMIT_MAX_REQUESTS} requests / {RATE_LIMIT_WINDOW_SECONDS // 60} min / session
- **Audit logging:** `{AUDIT_LOG_PATH}` (PHI-redacted)
        """
    )
    if os.path.exists(AUDIT_LOG_PATH):
        with st.expander("Recent audit log entries"):
            try:
                with open(AUDIT_LOG_PATH, "r") as f:
                    lines = f.readlines()[-10:]
                for line in lines:
                    st.caption(line.strip())
            except Exception as e:
                st.caption(f"Could not read audit log: {e}")

tab1, tab2 = st.tabs(["🛡️ Adaptive RAG Assistant", "📊 Top 20 Health Companies"])

# ── Tab 1: Adaptive RAG Assistant ──────────────────────────────────────────
with tab1:
    st.markdown("#### Step 1 — Submit a document")
    st.caption("Upload the PDF(s) you want the assistant to answer questions from. Questions "
               "outside the document's contents are automatically routed to a web search instead.")

    uploaded_files = st.file_uploader(
        "Upload PDF document(s)", type=["pdf"], accept_multiple_files=True, key="doc_uploader"
    )

    process_clicked = st.button(
        "📥 Submit & Process Document", type="primary", disabled=not uploaded_files
    )

    if process_clicked:
        with st.spinner("Reading, chunking, and embedding your document(s)... this can take a moment."):
            try:
                retriever = build_vectorstore_from_uploads(uploaded_files, models_and_tools["embd"])
                st.session_state["app_engine"] = build_graph(models_and_tools, retriever)
                st.session_state["doc_names"] = [f.name for f in uploaded_files]
                st.session_state["doc_processed"] = True
                st.success(f"✅ Processed {len(uploaded_files)} document(s): "
                           f"{', '.join(st.session_state['doc_names'])}")
            except Exception as e:
                st.session_state["doc_processed"] = False
                st.error(f"Failed to process document(s): {e}")

    if st.session_state.get("doc_processed"):
        st.info(f"📄 Active document(s) for this session: {', '.join(st.session_state.get('doc_names', []))}")

    st.markdown("---")

    if not st.session_state.get("doc_processed"):
        st.warning("⬆️ Submit a document above before asking questions — the RAG pipeline has nothing to retrieve from yet.")
    else:
        st.markdown("#### Step 2 — Ask a question about your document, or anything else to trigger a web search routing:")

        # Recommended sample queries
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📚 Try: What is this document about?"):
                st.session_state.user_query = "What is this document about?"
        with col2:
            if st.button("🌐 Try: Who won the world cup 2011 in cricket?"):
                st.session_state.user_query = "who won the world cup 2011 in cricket?"

        # Main text input
        user_input = st.text_input(
            "Enter your question here:",
            value=st.session_state.get("user_query", ""),
            key="main_input"
        )
        st.caption("Please don't enter real patient names or identifiers — this assistant automatically "
                   "redacts anything that looks like PHI/PII, but it's best not to type it in the first place.")

        if st.button("Run Adaptive Agent", type="primary") or user_input:
            dialog_rail_allowed, dialog_rail_message = dialog_rail_check()
            if user_input.strip() == "":
                st.error("Please enter a valid query.")
            elif not dialog_rail_allowed:
                st.error(dialog_rail_message)
            elif not check_rate_limit():
                st.error(f"⏳ Rate limit exceeded ({RATE_LIMIT_MAX_REQUESTS} requests / "
                         f"{RATE_LIMIT_WINDOW_SECONDS // 60} min). Please wait a moment before trying again.")
            else:
                if "user_query" in st.session_state:
                    del st.session_state.user_query

                with st.spinner("Agent thinking & self-correcting via Adaptive RAG..."):
                    try:
                        inputs = {"question": user_input}
                        output = st.session_state["app_engine"].invoke(inputs)
                        dialog_rail_record(violated=bool(output.get("blocked")))

                        if output.get("blocked"):
                            st.error(f"🚫 {output.get('block_reason', 'Request blocked by safety guardrails.')}")
                        else:
                            res_col, doc_col = st.columns([3, 2])

                            with res_col:
                                st.success("### Final Generation")
                                st.write(output.get("generation", "No generation produced."))
                                st.info(f"**Processed Question:** {output.get('question')}")

                                flags = output.get("safety_flags", {})
                                if flags.get("phi_redacted_input") or flags.get("phi_redacted_output"):
                                    st.warning("🔒 Potential PHI/PII was detected and automatically redacted "
                                               "in this interaction.")

                            with doc_col:
                                st.markdown("### Contextual Sources Used")
                                docs = output.get("documents", [])
                                if isinstance(docs, list):
                                    for idx, doc in enumerate(docs):
                                        meta = getattr(doc, 'metadata', {})
                                        page_info = f" | Page {meta.get('page_label', idx)}" if meta.get('page_label') else ""
                                        with st.expander(f"Source [{idx+1}]{page_info}"):
                                            st.caption(f"Source metadata: {meta.get('source', 'Local/Search Context')}")
                                            st.write(doc.page_content)
                                else:
                                    with st.expander("Web Context Data"):
                                        st.write(str(docs))

                    except Exception as e:
                        st.error(f"An error occurred during workflow execution: {e}")

# ── Tab 2: Top 20 Health Companies ─────────────────────────────────────────
with tab2:
    st.markdown("#### 📊 Top 20 US Health Companies — Live Financial Data")
    st.caption("Ranked live by market cap across a curated universe of large-cap US healthcare "
               "companies spanning pharma, biotech, medtech, insurers, and providers — data via "
               "Yahoo Finance, cached for 15 minutes per refresh.")

    REFRESH_COOLDOWN_SECONDS = 30
    last_refresh = st.session_state.get("tab2_last_refresh", 0)
    cooldown_remaining = REFRESH_COOLDOWN_SECONDS - (time.time() - last_refresh)

    if st.button("🔄 Fetch / Refresh Data", type="primary", key="tab2_refresh",
                  disabled=cooldown_remaining > 0):
        st.cache_data.clear()
        st.session_state["tab2_last_refresh"] = time.time()
    if cooldown_remaining > 0:
        st.caption(f"⏳ Refresh available again in {int(cooldown_remaining)}s — Yahoo Finance "
                   "rate-limits aggressively, so refreshing too often is more likely to hurt than help.")

    with st.spinner("Fetching live financial data from Yahoo Finance..."):
        df, fetch_errors, estimated_caps = fetch_health_companies()

    if df.empty:
        st.error("Couldn't fetch price data from Yahoo Finance right now.")
        st.caption("This now points at the price-history endpoint itself being unreachable (not just the "
                   "quote/market-cap endpoint), which is a step further than the usual rate-limiting. Waiting "
                   "a few minutes before refreshing again, or running this from a different network, usually fixes it.")
        if fetch_errors:
            with st.expander(f"🔍 Why it failed ({len(fetch_errors)} error(s))"):
                for symbol, reason in fetch_errors.items():
                    st.caption(f"**{symbol}**: {reason}")
    else:
        if estimated_caps:
            if len(estimated_caps) == len(df):
                st.info("ℹ️ Yahoo's live quote endpoint isn't reachable from this host right now (common on "
                        "cloud-hosted IPs), so **market cap below is estimated** as live price × a static "
                        "shares-outstanding figure. Price, day change, 52-week range, and the sparkline are "
                        "all still fully live.")
            else:
                with st.expander(f"ℹ️ {len(estimated_caps)} of {len(df)} companies are using an estimated "
                                  f"market cap (live quote endpoint unavailable for those tickers)"):
                    st.caption(", ".join(sorted(estimated_caps)))
        if fetch_errors:
            with st.expander(f"⚠️ {len(fetch_errors)} ticker(s) couldn't be fetched at all this round (showing the {len(df)} that worked)"):
                for symbol, reason in fetch_errors.items():
                    st.caption(f"**{symbol}**: {reason}")

        # Summary metrics
        st.markdown("### 📈 Market Overview")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Companies Tracked", len(df))
        m2.metric("Largest by Market Cap", df.iloc[0]["Company"])
        m3.metric("Combined Market Cap", f"${df['Market Cap ($B)'].sum():,.0f}B")
        avg_change = df["Day Δ (%)"].mean()
        m4.metric("Avg Day Change", f"{avg_change:+.2f}%", delta=f"{avg_change:+.2f}%")
        m5.metric("Data Source", "Yahoo Finance")

        st.markdown("---")

        # Quick visual of where market cap concentrates across the healthcare sub-sectors
        st.markdown("### 🧬 Market Cap by Subsector")
        subsector_totals = df.groupby("Subsector")["Market Cap ($B)"].sum().sort_values(ascending=False)
        st.bar_chart(subsector_totals)

        st.markdown("---")
        st.markdown("### 🏥 Company Rankings")

        search = st.text_input(
            "🔍 Filter by company, ticker, or subsector",
            key="tab2_search", placeholder="e.g. medtech, UNH, insurance"
        )
        display_df = df
        if search.strip():
            mask = df[["Ticker", "Company", "Subsector"]].apply(
                lambda col: col.str.contains(search, case=False, na=False)
            ).any(axis=1)
            display_df = df[mask]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Market Cap ($B)": st.column_config.ProgressColumn(
                    "Market Cap ($B)", format="$%.1fB",
                    min_value=0, max_value=float(df["Market Cap ($B)"].max()),
                ),
                "1M Price Trend": st.column_config.LineChartColumn(
                    "1M Price Trend", width="small",
                ),
                "Day Δ (%)": st.column_config.NumberColumn("Day Δ (%)", format="%.2f%%"),
                "Price ($)": st.column_config.NumberColumn("Price ($)", format="$%.2f"),
            },
        )

        st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
                   "(hit Refresh above to re-fetch live data)")

        csv = df.to_csv(index=False)
        st.download_button(
            label="⬇️ Download as CSV",
            data=csv,
            file_name=f"top20_health_companies_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="tab2_download"
        )
