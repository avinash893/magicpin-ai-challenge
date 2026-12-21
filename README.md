# Vera AI — magicpin AI Challenge Submission

Rebuilt merchant & customer WhatsApp engagement bot following the 4-context composition framework (`Category`, `Merchant`, `Trigger`, `Customer?`) and the 5-endpoint HTTP judging contract.

## Approach

- **4-context grounded composer ([composer.py](composer.py))**: Routes by `trigger.kind` across merchant-facing (`send_as="vera"`) and customer-facing (`send_as="merchant_on_behalf"`) messages. Anchors strictly on verifiable fields from the pushed contexts (digest sources, performance metrics, peer benchmarks, active service+price offers, customer aggregates, review themes, and open slots) and sanitizes category taboo terms and internal jargon.
- **Optional LLM polish**: Deterministic and zero-latency by default (`<10ms/call`, zero fabrication risk). Set `VERA_USE_LLM=1` with `GEMINI_API_KEY` or `GROQ_API_KEY` to enable `temperature=0` polishing with automatic fallback to the grounded draft.
- **Stateful versioned store ([state.py](state.py))**: Thread-safe in-memory store keyed by `(scope, context_id)` with idempotent `409 stale_version` handling, atomic version replacement, suppression-key dedup, merchant opt-out tracking, and cross-conversation inbound repetition counting.
- **Multi-turn replay handler ([conversation_handlers.py](conversation_handlers.py))**:
  - **Auto-reply detection**: Catches canned WhatsApp Business phrasing and repeated verbatim messages across turns/conversations — backs off (`wait`) once, then exits (`end`) gracefully.
  - **Hostile / opt-out handling**: Immediately ends and suppresses future outreach on explicit opt-outs or abuse.
  - **Intent-to-action handoff**: Detects commitment signals (English & Hinglish) and switches straight to concrete deliverables instead of re-qualifying.
  - **Curveball redirect**: Politely declines out-of-scope requests (e.g., GST/tax) and returns to the active trigger.
  - **Anti-repetition**: Prevents sending identical bodies verbatim in a conversation.
- **FastAPI server + Python contract ([bot.py](bot.py))**: Exposes `compose(category, merchant, trigger, customer=None)` plus `GET /v1/healthz`, `GET /v1/metadata`, `POST /v1/context`, `POST /v1/tick`, `POST /v1/reply`, and `POST /v1/teardown`.

## Tradeoffs

- **Deterministic grounded core vs. always-on LLM**: Eliminates hallucinations, timeouts (>30s), and API flakiness during live judging; optional LLM polish can be toggled without changing the safety floor.
- **1 proactive action per merchant per tick**: Trades raw throughput for lower spam risk and clean urgency ordering.
- **In-memory state**: Zero external dependencies for single-instance judging; would swap `BotState` to Redis/SQLite for multi-worker production.

## Additional Context That Would Help Most

- Live **appointment slot availability** and **real offer catalog source-of-truth** for customer-facing bookings.
- Per-merchant **last-contact channel & cooldown policy** (WhatsApp template approval status vs. open 24h session window).
- **Rich customer CRM visit notes** (last service outcome, preferred staff/stylist, family-member mapping).

## Run & Verify

```bash
pip install -r requirements.txt
pytest -v
python generate_submission.py
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Then run `python judge_simulator.py` against `http://localhost:8080` (configure `LLM_PROVIDER`/`LLM_API_KEY` in `judge_simulator.py` for LLM-scored runs).
