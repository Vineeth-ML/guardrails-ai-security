# Guardrails AI Security: HIPAA-Aware Adaptive RAG Assistant

A Streamlit app combining:
- **Tab 1** — an Adaptive RAG assistant (LangGraph + FAISS + Groq) that answers questions
  over PDFs you upload, routing off-topic questions to web search, behind four named
  AI-security guardrail layers.
- **Tab 2** — a live "Top 20 US Health Companies" financial dashboard (Yahoo Finance via
  `yfinance`).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in your real API keys
streamlit run app.py
```

You'll need API keys for:
- **Tavily** (web search routing)
- **Groq** (router/grader LLMs)
- **NVIDIA** (Llama-3.1-Nemotron-Safety-Guard-8B-v3, the guardrail classifier)
- **HuggingFace** (optional — only needed if you hit embedding-model rate limits)

## Project structure

```
.
├── app.py                       # Streamlit UI only - imports everything below
├── guardrails/
│   ├── phi.py                   # PHI_PATTERNS, redact_phi()
│   ├── jailbreak_shield.py      # JAILBREAK_SHIELD_PATTERNS, detect_jailbreak_shield()
│   ├── moderation.py            # NVIDIA Safety Guard client, classify_guardrail_layers()
│   ├── dialog_rail.py           # session-lockout logic (dialog_rail_check/record)
│   └── audit.py                 # log_interaction(), check_rate_limit()
├── rag/
│   └── pipeline.py              # load_models_and_tools, build_vectorstore_from_uploads,
│                                 # build_graph (LangGraph workflow + guardrail nodes)
├── dashboard/
│   └── health_companies.py      # HEALTH_TICKER_UNIVERSE, fetch_health_companies()
├── requirements.txt
├── .env.example                  # Copy to .env and fill in keys (gitignored)
├── .gitignore
├── README.md
└── audit_log.jsonl              # Auto-created at runtime - PHI-redacted (gitignored)
```

**Import order matters once**: `guardrails/moderation.py` instantiates its NVIDIA client
at *module import time* using `os.environ["NVIDIA_API_KEY"]`. `app.py` calls
`load_dotenv()` and sets all four env vars *before* importing any of the
`guardrails` / `rag` / `dashboard` packages, specifically so that client gets built
with a real key instead of an empty one. If you ever split `app.py` further or add a
new entrypoint, preserve that ordering.

### The four guardrail layers (see sidebar in-app for live status)

| Layer | Lives in | What it blocks |
|---|---|---|
| 🧭 Topic Guard | `guardrails/moderation.py` | Unauthorized advice, PII/privacy, fraud, political/misinformation, copyright, immoral/unethical |
| 🛑 Jailbreak Shield | `guardrails/jailbreak_shield.py` + `moderation.py` | Prompt injection, persona override, manipulation attempts |
| 🚫 Sensitive Topic Block | `guardrails/moderation.py` | Violence, weapons, self-harm, hate, illegal activity, malware, sexual content |
| 🔁 Dialog Rail | `guardrails/dialog_rail.py` | Session-level lockout after repeated violations across turns |

`rag/pipeline.py`'s `build_graph()` wires `input_guardrail` / `output_guardrail` nodes
that call into the layers above; `app.py` calls the Dialog Rail directly around each
agent invocation, since it needs to persist across separate `.invoke()` calls.

## Known limitations

- **Yahoo Finance's quote endpoint** (used for live market cap) is frequently
  unreachable from cloud-hosted IPs — `dashboard/health_companies.py` falls back to
  `live_price × static shares-outstanding` when that happens, and `app.py` discloses
  this in the UI. Price, day-change %, and 52-week range are unaffected (they use a
  different, more reliable endpoint).
- The Topic Guard / Sensitive Topic Block split (`GUARDRAIL_LAYER_KEYWORDS` in
  `guardrails/moderation.py`) is a keyword mapping over the safety model's free-text
  category output, not a separate enforcement mechanism — it's cosmetic/explanatory,
  not load-bearing.
- `audit_log.jsonl` grows unbounded; rotate or prune it for long-running deployments.
- This split was done without being able to run it against live API keys in the
  environment it was built in (no network access to Groq/NVIDIA/HuggingFace/Yahoo
  Finance) - the full cross-module import chain was verified (no `ImportError` /
  circular imports / missing names), but a real `streamlit run app.py` with your own
  keys is worth doing as a smoke test before relying on this.
