"""Thread-safe in-memory state store for the Vera engagement bot."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

VALID_SCOPES = ("category", "merchant", "customer", "trigger")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def normalize_text(text: str) -> str:
    """Normalize text for duplicate / auto-reply comparison."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (text or "").lower())).strip()


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    category_slug: Optional[str] = None
    send_as: str = "vera"
    turns: list[dict[str, Any]] = field(default_factory=list)
    sent_bodies: set[str] = field(default_factory=set)
    ended: bool = False
    end_reason: Optional[str] = None
    wait_until: Optional[float] = None
    auto_reply_count: int = 0
    last_bot_body: Optional[str] = None
    mode: str = "outreach"  # outreach | action | ended

    def record_bot_turn(self, body: str, cta: str = "none", ts: Optional[str] = None) -> None:
        self.turns.append({
            "from": self.send_as,
            "message": body,
            "cta": cta,
            "ts": ts or utc_now_iso(),
        })
        if body:
            self.sent_bodies.add(normalize_text(body))
            self.last_bot_body = body

    def record_user_turn(self, from_role: str, message: str, ts: Optional[str] = None) -> None:
        self.turns.append({
            "from": from_role,
            "message": message,
            "ts": ts or utc_now_iso(),
        })

    def has_sent(self, body: str) -> bool:
        return normalize_text(body) in self.sent_bodies

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "merchant_id": self.merchant_id,
            "customer_id": self.customer_id,
            "trigger_id": self.trigger_id,
            "category_slug": self.category_slug,
            "send_as": self.send_as,
            "turns": list(self.turns),
            "ended": self.ended,
            "end_reason": self.end_reason,
            "auto_reply_count": self.auto_reply_count,
            "mode": self.mode,
        }


class BotState:
    """In-memory versioned context & conversation state store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.started_at: float = time.time()
        self._contexts: dict[tuple[str, str], dict[str, Any]] = {}
        self._conversations: dict[str, ConversationState] = {}
        self._suppressed_keys: set[str] = set()
        self._sent_triggers: set[str] = set()
        self._opted_out_merchants: set[str] = set()
        # merchant_id -> {normalized_text: count}
        self._merchant_inbound_counts: dict[str, dict[str, int]] = {}
        self._merchant_auto_reply_hits: dict[str, int] = {}

    def uptime_seconds(self) -> int:
        return int(time.time() - self.started_at)

    def context_counts(self) -> dict[str, int]:
        counts = {scope: 0 for scope in VALID_SCOPES}
        with self._lock:
            for scope, _ in self._contexts:
                counts[scope] = counts.get(scope, 0) + 1
        return counts

    def push_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
        delivered_at: str,
    ) -> tuple[int, dict[str, Any]]:
        if scope not in VALID_SCOPES:
            return 400, {
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"Expected one of {list(VALID_SCOPES)}, got '{scope}'",
            }
        if not context_id or not isinstance(version, int) or version < 1:
            return 400, {
                "accepted": False,
                "reason": "invalid_payload",
                "details": "context_id must be non-empty and version must be a positive integer",
            }

        key = (scope, context_id)
        with self._lock:
            cur = self._contexts.get(key)
            if cur is not None and cur["version"] >= version:
                return 409, {
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": cur["version"],
                }
            stored_at = utc_now_iso()
            self._contexts[key] = {
                "version": version,
                "payload": payload,
                "delivered_at": delivered_at,
                "stored_at": stored_at,
            }
            return 200, {
                "accepted": True,
                "ack_id": f"ack_{context_id}_v{version}",
                "stored_at": stored_at,
            }

    def get_context(self, scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
        if not context_id:
            return None
        with self._lock:
            entry = self._contexts.get((scope, context_id))
            return entry["payload"] if entry else None

    def get_context_version(self, scope: str, context_id: Optional[str]) -> Optional[int]:
        if not context_id:
            return None
        with self._lock:
            entry = self._contexts.get((scope, context_id))
            return entry["version"] if entry else None

    def is_suppressed(self, suppression_key: Optional[str], trigger_id: Optional[str] = None) -> bool:
        with self._lock:
            if suppression_key and suppression_key in self._suppressed_keys:
                return True
            if trigger_id and trigger_id in self._sent_triggers:
                return True
            return False

    def mark_sent(self, suppression_key: Optional[str], trigger_id: Optional[str] = None) -> None:
        with self._lock:
            if suppression_key:
                self._suppressed_keys.add(suppression_key)
            if trigger_id:
                self._sent_triggers.add(trigger_id)

    def is_merchant_opted_out(self, merchant_id: Optional[str]) -> bool:
        if not merchant_id:
            return False
        with self._lock:
            return merchant_id in self._opted_out_merchants

    def opt_out_merchant(self, merchant_id: Optional[str]) -> None:
        if not merchant_id:
            return
        with self._lock:
            self._opted_out_merchants.add(merchant_id)

    def get_or_create_conversation(
        self,
        conversation_id: str,
        merchant_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        trigger_id: Optional[str] = None,
        category_slug: Optional[str] = None,
        send_as: str = "vera",
    ) -> ConversationState:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                conv = ConversationState(
                    conversation_id=conversation_id,
                    merchant_id=merchant_id,
                    customer_id=customer_id,
                    trigger_id=trigger_id,
                    category_slug=category_slug,
                    send_as=send_as,
                )
                self._conversations[conversation_id] = conv
            else:
                if merchant_id and not conv.merchant_id:
                    conv.merchant_id = merchant_id
                if customer_id and not conv.customer_id:
                    conv.customer_id = customer_id
                if trigger_id and not conv.trigger_id:
                    conv.trigger_id = trigger_id
                if category_slug and not conv.category_slug:
                    conv.category_slug = category_slug
            return conv

    def record_merchant_message(self, merchant_id: Optional[str], message: str) -> int:
        """Increment and return how many times this merchant sent this exact normalized message."""
        if not merchant_id:
            return 1
        norm = normalize_text(message)
        if not norm:
            return 1
        with self._lock:
            counts = self._merchant_inbound_counts.setdefault(merchant_id, {})
            counts[norm] = counts.get(norm, 0) + 1
            return counts[norm]

    def increment_merchant_auto_reply(self, merchant_id: Optional[str]) -> int:
        if not merchant_id:
            return 1
        with self._lock:
            new_val = self._merchant_auto_reply_hits.get(merchant_id, 0) + 1
            self._merchant_auto_reply_hits[merchant_id] = new_val
            return new_val

    def teardown(self) -> None:
        with self._lock:
            self._contexts.clear()
            self._conversations.clear()
            self._suppressed_keys.clear()
            self._sent_triggers.clear()
            self._opted_out_merchants.clear()
            self._merchant_inbound_counts.clear()
            self._merchant_auto_reply_hits.clear()
