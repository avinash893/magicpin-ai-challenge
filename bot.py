"""magicpin AI Challenge — Vera Merchant & Customer Engagement Bot.

Supports:
1. Direct Python interface: `compose(category, merchant, trigger, customer=None) -> dict`
2. HTTP FastAPI service exposing all 5 judging endpoints (+ optional /v1/teardown):
   - GET  /v1/healthz
   - GET  /v1/metadata
   - POST /v1/context
   - POST /v1/tick
   - POST /v1/reply
   - POST /v1/teardown

Run:
    uvicorn bot:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from composer import compose_message
from conversation_handlers import respond as handle_reply
from state import BotState, utc_now_iso

MAX_ACTIONS_PER_TICK = 20

app = FastAPI(title="Vera AI — magicpin Challenge Bot", version="1.0.0")
STATE = BotState()


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compose a grounded WhatsApp message from the 4 context layers."""
    result = compose_message(category, merchant, trigger, customer)
    return {
        "body": result["body"],
        "cta": result["cta"],
        "send_as": result["send_as"],
        "suppression_key": result["suppression_key"],
        "rationale": result["rationale"],
    }


def _is_trigger_expired(trigger: dict[str, Any], now_iso: Optional[str]) -> bool:
    if os.environ.get("VERA_ENFORCE_EXPIRY") != "1":
        return False
    exp = trigger.get("expires_at")
    if not exp or not now_iso:
        return False
    try:
        exp_dt = datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
        now_dt = datetime.fromisoformat(str(now_iso).replace("Z", "+00:00"))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        return exp_dt < now_dt
    except Exception:
        return False


def _build_conversation_id(merchant_id: str, trigger_id: str, customer_id: Optional[str]) -> str:
    if customer_id:
        return f"conv_{customer_id}_{trigger_id}"
    return f"conv_{merchant_id}_{trigger_id}"


# =============================================================================
# REQUEST SCHEMAS
# =============================================================================

class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str = ""


class TickRequest(BaseModel):
    now: str = ""
    available_triggers: list[str] = []


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: str = ""
    turn_number: int = 1


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": STATE.uptime_seconds(),
        "contexts_loaded": STATE.context_counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": "Avinash — Vera Rebuilt",
        "team_members": ["Avinash"],
        "model": "hybrid-grounded-composer-v1 (optional gemini-2.0-flash/groq polish)",
        "approach": "4-context grounded router with taboo sanitization, dedup suppression, cross-conversation auto-reply detection, and instant intent-to-action handoff",
        "contact_email": "avinash@example.com",
        "version": "1.0.0",
        "submitted_at": utc_now_iso(),
    }


@app.post("/v1/context")
async def push_context(body: ContextPushRequest) -> JSONResponse:
    status_code, resp = STATE.push_context(
        scope=body.scope,
        context_id=body.context_id,
        version=body.version,
        payload=body.payload,
        delivered_at=body.delivered_at or utc_now_iso(),
    )
    return JSONResponse(status_code=status_code, content=resp)


@app.post("/v1/tick")
async def tick(body: TickRequest) -> dict[str, Any]:
    actions: list[dict[str, Any]] = []
    seen_merchants_this_tick: set[str] = set()

    # Sort available triggers by urgency (descending) so highest-value triggers fire first
    candidates: list[tuple[int, str, dict[str, Any]]] = []
    for trg_id in body.available_triggers:
        trg = STATE.get_context("trigger", trg_id)
        if not trg:
            continue
        if _is_trigger_expired(trg, body.now):
            continue
        urgency = int(trg.get("urgency", 1) or 1)
        candidates.append((urgency, trg_id, trg))
    candidates.sort(key=lambda item: item[0], reverse=True)

    for _, trg_id, trg in candidates:
        if len(actions) >= MAX_ACTIONS_PER_TICK:
            break

        merchant_id = trg.get("merchant_id")
        if not merchant_id:
            continue
        if STATE.is_merchant_opted_out(merchant_id):
            continue

        suppression_key = trg.get("suppression_key") or f"{trg.get('kind', 'generic')}:{merchant_id}"
        if STATE.is_suppressed(suppression_key, trg_id):
            continue

        # Avoid spamming the same merchant multiple times in a single tick
        if merchant_id in seen_merchants_this_tick:
            continue

        merchant = STATE.get_context("merchant", merchant_id)
        if not merchant:
            continue
        category_slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category")
        category = STATE.get_context("category", category_slug)
        if not category:
            continue

        customer_id = trg.get("customer_id")
        customer = STATE.get_context("customer", customer_id) if customer_id else None

        composed = compose_message(category, merchant, trg, customer)
        conv_id = _build_conversation_id(merchant_id, trg_id, customer_id)

        conv = STATE.get_or_create_conversation(
            conversation_id=conv_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            trigger_id=trg_id,
            category_slug=category_slug,
            send_as=composed["send_as"],
        )
        conv.record_bot_turn(composed["body"], cta=composed["cta"], ts=body.now or utc_now_iso())

        STATE.mark_sent(composed["suppression_key"], trg_id)
        seen_merchants_this_tick.add(merchant_id)

        actions.append({
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": composed["send_as"],
            "trigger_id": trg_id,
            "template_name": composed["template_name"],
            "template_params": composed["template_params"],
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        })

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    merchant = STATE.get_context("merchant", body.merchant_id)
    category_slug = merchant.get("category_slug") if merchant else None
    category = STATE.get_context("category", category_slug) if category_slug else None
    customer = STATE.get_context("customer", body.customer_id)

    conv = STATE.get_or_create_conversation(
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id,
        customer_id=body.customer_id,
        category_slug=category_slug,
        send_as="merchant_on_behalf" if body.customer_id else "vera",
    )
    trigger = STATE.get_context("trigger", conv.trigger_id)

    conv.record_user_turn(body.from_role, body.message, ts=body.received_at or utc_now_iso())
    repeat_count = STATE.record_merchant_message(body.merchant_id, body.message)

    result = handle_reply(
        state=conv,
        merchant_message=body.message,
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        repeat_count=repeat_count,
        merchant_auto_hits=STATE._merchant_auto_reply_hits.get(body.merchant_id or "", 0),
    )

    if conv.end_reason == "hostile_or_optout":
        STATE.opt_out_merchant(body.merchant_id)
    elif conv.end_reason == "auto_reply_detected" or result.get("action") == "wait":
        if "auto-reply" in result.get("rationale", "").lower():
            STATE.increment_merchant_auto_reply(body.merchant_id)

    return result


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    STATE.teardown()
    return {"status": "wiped", "contexts_loaded": STATE.context_counts()}
