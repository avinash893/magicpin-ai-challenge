"""Multi-turn conversation handler for Vera (/v1/reply and direct replay tests).

Handles:
1. Auto-reply detection (canned phrasing + cross-turn/cross-conv repetition)
2. Hostile / opt-out detection -> graceful end + suppression
3. Explicit intent transition -> immediate ACTION mode (no re-qualifying)
4. Out-of-scope / curveball requests -> polite decline + thread redirect
5. Wait / busy requests -> backoff timer
6. Engaged follow-ups (abstract / draft / slot booking)
7. Anti-repetition guarantee
"""

from __future__ import annotations

import re
from typing import Any, Optional

from state import ConversationState

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for reaching out",
    r"our team will respond",
    r"we will get back to you",
    r"will reply (shortly|soon|asap)",
    r"currently away",
    r"out of office",
    r"automated (message|reply|assistant)",
    r"auto[- ]?reply",
    r"business hours are",
    r"hamari team tak pahuncha",
    r"aapki jaankari ke liye.{0,30}shukriya",
    r"main ek automated",
]

HOSTILE_OPTOUT_PATTERNS = [
    r"\bstop messaging\b",
    r"\bstop texting\b",
    r"\bunsubscribe\b",
    r"\bdon'?t message\b",
    r"\bdo not message\b",
    r"\bnot interested\b",
    r"\buseless spam\b",
    r"\bspam\b",
    r"\bleave me alone\b",
    r"\bblock(ing)? you\b",
    r"\bfuck\b|\bidiot\b|\bscam\b|\bstupid\b",
    r"\bmat bhejo\b|\bband karo\b|\bnahi chahiye\b",
]

INTENT_ACTION_PATTERNS = [
    r"\blet'?s do it\b",
    r"\bok(ay)?\s+let'?s\b",
    r"\bgo ahead\b",
    r"\bdo it\b",
    r"\bsend (me )?(it|the abstract|the draft|details|link)\b",
    r"\bdraft (it|the|a )\b",
    r"\bi want to join\b",
    r"\bmujhe.{0,15}judr?na hai\b",
    r"\byes\b",
    r"\bconfirm\b",
    r"\bready\b",
    r"\bwhat'?s next\b",
    r"\bnext step\b",
    r"\bproceed\b",
    r"\bhaan\b|\bha\b|\btheek hai\b|\bkar do\b|\bchalega\b",
]

OUT_OF_SCOPE_PATTERNS = [
    r"\bgst\b",
    r"\bincome tax\b",
    r"\btax filing\b",
    r"\blegal advice\b",
    r"\blawyer\b",
    r"\bbank loan\b",
    r"\bstock market\b",
    r"\bweather forecast\b",
    r"\bcrypto\b",
]

WAIT_PATTERNS = [
    r"\bbusy right now\b",
    r"\bcall (me )?(later|tomorrow)\b",
    r"\bmessage (me )?(later|tomorrow)\b",
    r"\bping later\b",
    r"\babhi busy\b|\bbaad mein\b",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _is_auto_reply(message: str, repeat_count: int) -> bool:
    if _matches_any(message, AUTO_REPLY_PATTERNS):
        return True
    if repeat_count >= 2:
        return True
    return False


def _is_hostile_or_optout(message: str) -> bool:
    return _matches_any(message, HOSTILE_OPTOUT_PATTERNS)


def _is_explicit_intent(message: str) -> bool:
    return _matches_any(message, INTENT_ACTION_PATTERNS)


def _is_out_of_scope(message: str) -> bool:
    return _matches_any(message, OUT_OF_SCOPE_PATTERNS)


def _is_wait_request(message: str) -> bool:
    return _matches_any(message, WAIT_PATTERNS)


def _looks_hinglish(message: str) -> bool:
    hints = ("aap", "mujhe", "nahi", "kar", "hai", "hain", "baad", "mein", "bhejo", "theek", "haan", "shukriya")
    lower = message.lower()
    return sum(1 for w in hints if re.search(rf"\b{w}\b", lower)) >= 1


def _salutation(category: Optional[dict[str, Any]], merchant: Optional[dict[str, Any]]) -> str:
    if not merchant:
        return "there"
    ident = merchant.get("identity") or {}
    owner = (ident.get("owner_first_name") or "").strip()
    if not owner:
        name = (ident.get("name") or "").strip()
        owner = name.split()[0] if name else "there"
    slug = ((category or {}).get("slug") or merchant.get("category_slug") or "").lower()
    if slug == "dentists" and not owner.lower().startswith("dr"):
        return f"Dr. {owner}"
    return owner


def _active_offer_label(category: Optional[dict[str, Any]], merchant: Optional[dict[str, Any]]) -> str:
    if merchant:
        for o in merchant.get("offers") or []:
            if o.get("status") == "active" and o.get("title"):
                return o["title"]
    if category:
        cat_offers = category.get("offer_catalog") or []
        if cat_offers and cat_offers[0].get("title"):
            return cat_offers[0]["title"]
    return "your core service offer"


def _avoid_repeat(state: ConversationState, body: str, alt_suffix: str) -> str:
    if not state.has_sent(body):
        return body
    candidate = f"{body} {alt_suffix}".strip()
    if not state.has_sent(candidate):
        return candidate
    return f"Update: {candidate}"


def respond(
    state: ConversationState,
    merchant_message: str,
    category: Optional[dict[str, Any]] = None,
    merchant: Optional[dict[str, Any]] = None,
    trigger: Optional[dict[str, Any]] = None,
    customer: Optional[dict[str, Any]] = None,
    repeat_count: int = 1,
    merchant_auto_hits: int = 0,
) -> dict[str, Any]:
    """Generate the next conversational action: send | wait | end."""
    msg = (merchant_message or "").strip()
    if state.ended:
        return {
            "action": "end",
            "rationale": "Conversation already closed; suppressing further outreach.",
        }

    # 1. Hostile or explicit opt-out -> end immediately
    if _is_hostile_or_optout(msg):
        state.ended = True
        state.mode = "ended"
        state.end_reason = "hostile_or_optout"
        return {
            "action": "end",
            "rationale": "Merchant expressed explicit opt-out or hostility; ending gracefully and suppressing future outreach.",
        }

    # 2. Auto-reply detection (canned phrasing OR repeated verbatim text)
    if _is_auto_reply(msg, repeat_count):
        state.auto_reply_count += 1
        total_auto = max(state.auto_reply_count, merchant_auto_hits, repeat_count)
        if total_auto >= 2:
            state.ended = True
            state.mode = "ended"
            state.end_reason = "auto_reply_detected"
            return {
                "action": "end",
                "rationale": f"Detected repeated automated reply (count={total_auto}); ending gracefully instead of wasting turns.",
            }
        return {
            "action": "wait",
            "wait_seconds": 14400,
            "rationale": "Detected canned WhatsApp Business auto-reply; backing off 4 hours to wait for the owner.",
        }

    # 3. Wait / busy request
    if _is_wait_request(msg):
        return {
            "action": "wait",
            "wait_seconds": 3600,
            "rationale": "Merchant indicated they are busy; backing off 60 minutes.",
        }

    # 4. Out-of-scope curveball -> polite boundary + redirect to thread
    if _is_out_of_scope(msg):
        topic = ((trigger or {}).get("kind") or "your GBP update").replace("_", " ")
        sal = _salutation(category, merchant)
        body = (
            f"I'll have to leave that to your CA/specialist — it's outside what I can handle directly. "
            f"Back to {topic} for {sal}: ready for me to share the draft copy?"
        )
        body = _avoid_repeat(state, body, "Reply YES whenever you want to pick this back up.")
        state.record_bot_turn(body, cta="binary_yes_no")
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Politely declined out-of-scope request (e.g., GST/tax) and redirected back to the active trigger.",
        }

    # 5. Explicit intent transition -> ACTION MODE immediately (no qualifying questions!)
    if _is_explicit_intent(msg):
        state.mode = "action"
        biz = ((merchant or {}).get("identity") or {}).get("name") or "your listing"
        offer = _active_offer_label(category, merchant)
        lower = msg.lower()
        use_hi = _looks_hinglish(msg)
        if "abstract" in lower or "draft" in lower:
            body = (
                f"Done — sending the brief and a ready-to-share WhatsApp/GBP draft for {biz} now:\n"
                f"\"Quick update from {biz}: {offer}. Reply here to book your slot this week.\"\n"
                f"Confirm and I'll proceed with publishing the next step."
            )
        elif use_hi:
            body = (
                f"Done! Maine {biz} ke liye next step prepare kar diya hai — offer highlight: {offer}. "
                f"Here is the draft ready to go live; confirm kijiye aur main immediately proceed karti hoon."
            )
        else:
            body = (
                f"Done — moving ahead for {biz} right now. Here is your ready-to-go next step:\n"
                f"1. Drafted update featuring {offer}\n"
                f"2. Ready to publish on your Google profile + share on WhatsApp\n"
                f"Confirm to proceed and I'll lock it in."
            )
        body = _avoid_repeat(state, body, "I have the action queued on my side.")
        state.record_bot_turn(body, cta="binary_yes_no")
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Explicit commitment detected; switched immediately from outreach to action mode with a concrete deliverable and no qualifying questions.",
        }

    # 6. Slot selection / numeric reply for customer-facing booking
    if re.fullmatch(r"\s*[12]\s*", msg):
        choice = msg.strip()
        body = f"Done — noted option {choice}. We're confirming your preferred slot now and will send the final confirmation shortly."
        body = _avoid_repeat(state, body, "Reply anytime if you need to adjust the time.")
        state.record_bot_turn(body, cta="none")
        return {
            "action": "send",
            "body": body,
            "cta": "none",
            "rationale": f"Honored customer slot choice ({choice}) immediately.",
        }

    # 7. Default engaged follow-up (keeps thread concrete and concise)
    biz = ((merchant or {}).get("identity") or {}).get("name") or "your business"
    offer = _active_offer_label(category, merchant)
    if _looks_hinglish(msg):
        body = (
            f"Samajh gayi! {biz} ke liye main ek ready draft bana sakti hoon featuring {offer} "
            f"so you can review and approve in 1 step. Reply YES and I'll send the draft now."
        )
    else:
        body = (
            f"Got it — here's the fastest next step for {biz}: I've prepared a short draft featuring {offer} "
            f"that you can review before it goes live. Reply YES and I'll send it over."
        )
    body = _avoid_repeat(state, body, "Happy to tweak the copy to match what you asked.")
    state.record_bot_turn(body, cta="binary_yes_no")
    return {
        "action": "send",
        "body": body,
        "cta": "binary_yes_no",
        "rationale": "Acknowledged merchant message and offered one low-friction, concrete next step.",
    }
