"""4-context message composition engine for Vera.

Works deterministically with zero external network calls by default, and
optionally supports an LLM backend (Gemini / Groq / OpenAI) when
`VERA_USE_LLM=1` is set in the environment, with automatic grounded fallback.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional
from urllib import request as urlrequest

TABOO_DEFAULT = (
    "guaranteed",
    "100% safe",
    "completely cure",
    "miracle",
    "best in city",
)

# Phrases that should never appear in merchant/customer messages
JARGON_REPLACEMENTS = {
    "ctr_below_peer_median": "below nearby clinics/businesses on click-through",
    "stale_posts": "Google posts haven't been updated recently",
    "high_risk_adult_cohort": "high-risk adult patients",
    "lapsed_soft": "due for a visit",
    "lapsed_hard": "it's been a while",
    "merchant_no_reply": "",
}


def _first_name(merchant: dict[str, Any]) -> str:
    ident = merchant.get("identity", {}) or {}
    owner = (ident.get("owner_first_name") or "").strip()
    if owner:
        return owner
    name = (ident.get("name") or "there").strip()
    return name.split()[0] if name else "there"


def _salutation(category: dict[str, Any], merchant: dict[str, Any]) -> str:
    slug = (category.get("slug") or merchant.get("category_slug") or "").lower()
    owner = _first_name(merchant)
    if slug == "dentists":
        return owner if owner.lower().startswith("dr") else f"Dr. {owner}"
    return owner


def _prefers_hinglish(merchant: dict[str, Any], customer: Optional[dict[str, Any]] = None) -> bool:
    if customer:
        pref = ((customer.get("identity", {}) or {}).get("language_pref") or "").lower()
        return "hi" in pref
    langs = [str(x).lower() for x in ((merchant.get("identity", {}) or {}).get("languages") or [])]
    return "hi" in langs and "en" not in langs[:0] and len(langs) >= 2 and langs[0] == "hi"


def _customer_lang_pref(customer: Optional[dict[str, Any]]) -> str:
    if not customer:
        return "en"
    return ((customer.get("identity", {}) or {}).get("language_pref") or "en").lower()


def _find_digest_item(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    payload = trigger.get("payload") or {}
    top_id = payload.get("top_item_id")
    digest = category.get("digest") or []
    if top_id:
        for item in digest:
            if item.get("id") == top_id:
                return item
    kind = (trigger.get("kind") or "").lower()
    if kind == "regulation_change":
        for item in digest:
            if item.get("kind") == "compliance":
                return item
    if kind == "cde_opportunity":
        for item in digest:
            if item.get("kind") == "cde":
                return item
    if kind == "research_digest":
        for item in digest:
            if item.get("kind") == "research":
                return item
    return digest[0] if digest else None


def _active_offers(merchant: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")]


def _primary_offer_title(category: dict[str, Any], merchant: dict[str, Any]) -> Optional[str]:
    active = _active_offers(merchant)
    if active:
        return active[0]["title"]
    catalog = category.get("offer_catalog") or []
    if catalog:
        return catalog[0].get("title")
    return None


def _sanitize_taboos(text: str, category: dict[str, Any]) -> str:
    voice = category.get("voice") or {}
    taboos = list(voice.get("vocab_taboo") or voice.get("taboos") or [])
    cleaned = text
    for t in taboos:
        raw = str(t).split("(")[0].strip()
        if not raw or len(raw) < 4:
            continue
        if re.search(re.escape(raw), cleaned, flags=re.IGNORECASE):
            cleaned = re.sub(re.escape(raw), "", cleaned, flags=re.IGNORECASE)
    for k, v in JARGON_REPLACEMENTS.items():
        if k in cleaned:
            cleaned = cleaned.replace(k, v)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _fmt_pct(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    pct = num * 100 if abs(num) <= 1.5 else num
    return f"{abs(pct):.0f}%"


def _build_template_meta(
    kind: str,
    send_as: str,
    salutation: str,
    hook: str,
    cta_line: str,
) -> tuple[str, list[str]]:
    prefix = "merchant" if send_as == "merchant_on_behalf" else "vera"
    safe_kind = re.sub(r"[^a-z0-9_]+", "_", kind.lower()).strip("_") or "generic"
    return f"{prefix}_{safe_kind}_v1", [salutation, hook[:220], cta_line[:160]]


def _compose_customer_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any],
) -> tuple[str, str, str, str]:
    """Return (body, cta, hook, rationale) for customer-facing send_as='merchant_on_behalf'."""
    slug = (category.get("slug") or merchant.get("category_slug") or "").lower()
    kind = (trigger.get("kind") or "").lower()
    payload = trigger.get("payload") or {}
    biz_name = (merchant.get("identity", {}) or {}).get("name", "our clinic")
    locality = (merchant.get("identity", {}) or {}).get("locality", "")
    owner = _first_name(merchant)
    c_ident = customer.get("identity", {}) or {}
    c_name = (c_ident.get("name") or "there").split("(")[0].strip()
    is_parent = "parent:" in (c_ident.get("name") or "").lower()
    lang = _customer_lang_pref(customer)
    use_hi = "hi" in lang
    rel = customer.get("relationship") or {}
    prefs = customer.get("preferences") or {}
    active = _active_offers(merchant)
    offer_str = active[0]["title"] if active else None
    slots = payload.get("available_slots") or []
    slot_labels = [s.get("label") for s in slots if isinstance(s, dict) and s.get("label")]

    if kind == "recall_due":
        last_date = payload.get("last_service_date") or rel.get("last_visit") or ""
        service_due = (payload.get("service_due") or "routine checkup").replace("_", " ")
        price_bit = f" ({offer_str})" if offer_str else ""
        if slot_labels and len(slot_labels) >= 2:
            slot_text = (
                f"Apke liye 2 slots ready hain: {slot_labels[0]} ya {slot_labels[1]}."
                if use_hi
                else f"Two open slots for you: {slot_labels[0]} or {slot_labels[1]}."
            )
            cta_line = f"Reply 1 for {slot_labels[0].split(',')[0]}, 2 for {slot_labels[1].split(',')[0]}, or share a time that works."
        elif slot_labels:
            slot_text = f"Next open slot: {slot_labels[0]}."
            cta_line = "Reply YES to reserve it, or share another time that works."
        else:
            pref_slot = (prefs.get("preferred_slots") or "").replace("_", " ")
            slot_text = f"We can keep a {pref_slot} slot ready." if pref_slot else "We have open slots this week."
            cta_line = "Reply YES and we'll confirm your slot."
        date_clause = f"since {last_date}" if last_date else "since your last visit"
        body = f"Hi {c_name}, {biz_name} here. Quick reminder — your {service_due} recall is due ({date_clause}){price_bit}. {slot_text} {cta_line}"
        cta = "multi_choice" if len(slot_labels) >= 2 else "binary_yes_no"
        hook = f"{service_due} recall due"
        rationale = f"Customer-facing recall grounded in last visit ({last_date or 'CRM'}), active offer ({offer_str or 'none'}), and preferred/available slots; honored language={lang}."
        return body, cta, hook, rationale

    if kind == "wedding_package_followup":
        days = payload.get("days_to_wedding")
        wedding_date = payload.get("wedding_date") or prefs.get("wedding_date")
        trial_done = payload.get("trial_completed") or rel.get("last_visit")
        next_step = (payload.get("next_step_window_open") or "bridal prep plan").replace("_", " ")
        days_bit = f"{days} days to your wedding" if days else f"with your wedding on {wedding_date}" if wedding_date else "ahead of your wedding"
        trial_bit = f" following your {trial_done} trial" if trial_done else ""
        pref_slot = (prefs.get("preferred_slots") or "weekend").replace("_", " ")
        body = (
            f"Hi {c_name}, {owner} from {biz_name} ({locality}) here. {days_bit.capitalize()}{trial_bit} — "
            f"this is the right window to map out your {next_step}. "
            f"Want me to hold your preferred {pref_slot} slot to finalize the plan? Reply YES to confirm."
        )
        return body, "binary_yes_no", f"{days_bit} — {next_step}", "Bridal followup honoring trial date, wedding countdown, and slot preference without inventing unverified package pricing."

    if kind == "chronic_refill_due":
        services = [s.replace("chronic_rx_", "") for s in (rel.get("services_received") or []) if s and s != "..."]
        med_list = ", ".join(services[:4]) if services else "your regular monthly medicines"
        is_senior = bool(c_ident.get("senior_citizen"))
        via_son = "via_son" in str(prefs.get("channel") or "").lower()
        greet = "Namaste" if (use_hi or is_senior) else f"Hi {c_name}"
        subject = f"{c_name} ji ki" if (use_hi and is_senior) else "your"
        due_date = payload.get("due_date") or payload.get("refill_due_date") or "soon"
        offer_note = f" ({offer_str} available)." if offer_str else "."
        delivery = "Home delivery to your saved address is available" if prefs.get("delivery_address") == "saved" else "Pickup or delivery can be arranged"
        body = (
            f"{greet} — {biz_name}{f', {locality}' if locality else ''} here. "
            f"Reminder that {subject} monthly refill ({med_list}) is due ({due_date}){offer_note} "
            f"{delivery}. Reply CONFIRM to prepare the exact same pack, or STOP to skip."
        )
        rationale = f"Respectful pharmacy refill reminder ({'via family contact' if via_son else 'direct'}) listing exact medicines from relationship history."
        return body, "binary_yes_no", f"refill due ({due_date})", rationale

    if kind in ("customer_lapsed_hard", "customer_lapsed_soft"):
        days = payload.get("days_since_last_visit")
        focus = (payload.get("previous_focus") or prefs.get("training_focus") or "").replace("_", " ")
        last_visit = rel.get("last_visit")
        when_bit = f"It's been {days} days" if days else f"It's been a while since your last visit ({last_visit})" if last_visit else "It's been a while"
        offer_bit = f" We have {offer_str} active right now." if offer_str else ""
        focus_bit = f" especially if you're still aiming for {focus}" if focus else ""
        if slug == "gyms":
            body = (
                f"Hi {c_name}, {owner} from {biz_name} here. {when_bit} — happens to everyone, no judgment.{offer_bit} "
                f"Happy to save a spot for you to ease back in{focus_bit}. Reply YES for this week's schedule, or STOP to pause reminders."
            )
        else:
            body = (
                f"Hi {c_name}, {biz_name} here. {when_bit}.{offer_bit} "
                f"Want us to hold a slot for you this week{focus_bit}? Reply YES or STOP."
            )
        rationale = f"Warm, no-shame winback grounded in lapse trigger ({days or last_visit}) and past focus ({focus or 'general'})."
        return body, "binary_yes_no", f"winback after {days or 'lapse'}", rationale

    if kind == "trial_followup":
        trial_date = payload.get("trial_date") or rel.get("last_visit") or "recent"
        next_opts = payload.get("next_session_options") or []
        opt_label = next_opts[0].get("label") if (next_opts and isinstance(next_opts[0], dict)) else None
        who = f"{c_name}'s" if is_parent else "your"
        opt_bit = f" Next session: {opt_label}." if opt_label else ""
        body = (
            f"Hi! {biz_name} here — hope you enjoyed {who} trial on {trial_date}.{opt_bit} "
            f"Want us to reserve a spot for the next session? Reply YES to confirm."
        )
        return body, "binary_yes_no", f"trial followup ({trial_date})", "Trial followup using exact trial date and next session option when provided."

    if kind == "appointment_tomorrow":
        slot = payload.get("slot_label") or payload.get("time") or "tomorrow"
        body = f"Hi {c_name}, quick reminder from {biz_name} — your appointment is scheduled for {slot}. Reply YES to confirm, or share if you need to reschedule."
        return body, "binary_yes_no", f"appointment {slot}", "Appointment confirmation with binary confirm/reschedule ask."

    # Default customer-facing
    offer_bit = f" Current offer: {offer_str}." if offer_str else ""
    body = f"Hi {c_name}, {biz_name} here checking in.{offer_bit} Reply YES if you'd like to book a convenient time, or STOP to opt out."
    return body, "binary_yes_no", "check-in", "Generic customer check-in fallback respecting merchant attribution and opt-out."


def _compose_merchant_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
) -> tuple[str, str, str, str]:
    """Return (body, cta, hook, rationale) for merchant-facing send_as='vera'."""
    slug = (category.get("slug") or merchant.get("category_slug") or "").lower()
    kind = (trigger.get("kind") or "").lower()
    payload = trigger.get("payload") or {}
    ident = merchant.get("identity") or {}
    biz_name = ident.get("name") or "your business"
    locality = ident.get("locality") or ""
    city = ident.get("city") or ""
    sal = _salutation(category, merchant)
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    offers = _active_offers(merchant)
    offer_str = offers[0]["title"] if offers else None
    catalog_offer = _primary_offer_title(category, merchant)
    signals = [str(s) for s in (merchant.get("signals") or [])]

    views = perf.get("views")
    calls = perf.get("calls")
    ctr = perf.get("ctr")
    peer_ctr = peer.get("avg_ctr")
    loc_tag = f" in {locality}" if locality else (f" in {city}" if city else "")

    if kind == "research_digest":
        item = _find_digest_item(category, trigger)
        if item:
            title = item.get("title") or "new category update"
            source = item.get("source") or "category digest"
            trial_n = item.get("trial_n")
            summary = item.get("summary") or ""
            segment = (item.get("patient_segment") or "").replace("_", " ")
            cohort_n = cust_agg.get("high_risk_adult_count")
            cohort_bit = (
                f" — relevant to your {cohort_n} high-risk adult patients"
                if (slug == "dentists" and cohort_n)
                else (f" (focus: {segment})" if segment else "")
            )
            n_bit = f" (n={trial_n:,})" if isinstance(trial_n, int) else ""
            # Pull the percentage from summary if present
            pct_match = re.search(r"\b\d+%", summary)
            pct_bit = f" ({pct_match.group(0)} impact)" if pct_match else ""
            body = (
                f"{sal}, new item in this week's digest{cohort_bit}: {title}{n_bit}{pct_bit}. "
                f"{item.get('actionable') or 'Worth a quick 2-min look.'} "
                f"Want me to send the brief + draft a customer WhatsApp note? — {source}"
            )
            rationale = f"External research digest anchored on '{source}' and merchant cohort data ({cohort_n or 'category-level'})."
            return body, "open_ended", title, rationale

    if kind == "regulation_change":
        item = _find_digest_item(category, trigger)
        deadline = payload.get("deadline_iso") or ""
        if item:
            source = item.get("source") or "official circular"
            title = item.get("title") or "Compliance update"
            summary = item.get("summary") or ""
            actionable = (item.get("actionable") or "Review your SOP before the deadline.").rstrip(".") + "."
            dl_bit = f" Deadline: {deadline}." if deadline else ""
            body = (
                f"{sal}, compliance update: {title}.{dl_bit} {summary} "
                f"Action: {actionable} Want me to put together a quick checklist for {biz_name}? — {source}"
            )
            rationale = f"High-urgency compliance trigger citing {source} with concrete deadline ({deadline or 'see circular'})."
            return body, "binary_yes_no", title, rationale

    if kind == "supply_alert":
        item_desc = payload.get("summary") or payload.get("topic") or payload.get("metric_or_topic") or "supply/recall alert"
        batches = payload.get("batches")
        batch_bit = f" ({', '.join(batches)})" if isinstance(batches, list) and batches else ""
        chronic = cust_agg.get("chronic_rx_count")
        cohort_bit = f" Across your {chronic} chronic-Rx customers," if chronic else ""
        body = (
            f"{sal}, urgent update: {item_desc}{batch_bit}.{cohort_bit} we should verify impacted stock and notify affected customers. "
            f"Want me to draft the customer alert + replacement note now?"
        )
        rationale = f"Urgent pharmacy supply alert grounded in payload details and chronic-Rx aggregate ({chronic or 'n/a'})."
        return body, "binary_yes_no", f"supply alert{batch_bit}", rationale

    if kind == "perf_dip":
        metric = payload.get("metric") or "calls"
        delta = _fmt_pct(payload.get("delta_pct") or (perf.get("delta_7d") or {}).get("calls_pct"))
        window = payload.get("window") or "7d"
        baseline = payload.get("vs_baseline")
        base_bit = f" (vs {baseline} typical)" if baseline is not None else ""
        delta_bit = f" down {delta}" if delta else " dipped"
        stats = []
        if views is not None:
            stats.append(f"{views:,} views")
        if calls is not None:
            stats.append(f"{calls} calls")
        if ctr is not None and peer_ctr is not None:
            stats.append(f"CTR {ctr*100:.1f}% vs peer {peer_ctr*100:.1f}%")
        stat_line = f" ({', '.join(stats)})" if stats else ""
        offer_nudge = (
            f" Running your '{offer_str}' offer on GBP can help recover {metric}."
            if offer_str
            else (f" Launching a specific offer like '{catalog_offer}' (instead of generic % off) usually lifts calls fastest." if catalog_offer else "")
        )
        unverified_bit = " Your GBP listing also shows unverified — fixing that protects visibility." if ident.get("verified") is False else ""
        body = (
            f"{sal}, quick flag on {biz_name}: your {window} {metric}{delta_bit}{base_bit}{stat_line}.{unverified_bit}{offer_nudge} "
            f"Want me to draft a 1-tap update + Google post to push this week? Reply YES to start."
        )
        rationale = f"Internal perf_dip on {metric} ({delta or 'down'}, {window}); combines merchant metrics, peer CTR, and verification/offer signals."
        return body, "binary_yes_no", f"{metric}{delta_bit} ({window})", rationale

    if kind == "seasonal_perf_dip":
        metric = payload.get("metric") or "views"
        delta = _fmt_pct(payload.get("delta_pct"))
        season_note = (payload.get("season_note") or "normal seasonal lull").replace("_", " ")
        total_ytd = cust_agg.get("total_unique_ytd")
        focus_bit = f" Focus retention on your {total_ytd} customers/members right now." if total_ytd else " Better to prioritize retention right now."
        body = (
            f"{sal}, your {metric} dipped {delta or 'recently'} this week — flagging that this matches the expected {season_note}, not a listing issue. "
            f"Better to hold extra ad spend until peak demand returns.{focus_bit} "
            f"Want me to draft a retention check-in message for your active regulars? Reply YES."
        )
        rationale = f"Reframes seasonal {metric} dip ({delta or 'down'}) to prevent wasted ad spend and pivots to retention."
        return body, "binary_yes_no", f"seasonal {metric} dip ({season_note})", rationale

    if kind == "perf_spike":
        delta = _fmt_pct(payload.get("delta_pct") or (perf.get("delta_7d") or {}).get("views_pct"))
        stat_bit = f" ({views:,} views, {calls} calls in 30d)" if (views is not None and calls is not None) else ""
        body = (
            f"{sal}, good momentum at {biz_name}{loc_tag} — performance is up {delta or 'noticeably'} recently{stat_bit}. "
            f"Want me to capture this wave with a quick Google post highlighting {offer_str or catalog_offer or 'your top service'}? Reply YES."
        )
        rationale = f"Internal perf_spike ({delta or 'up'}) used to lock in momentum with a low-friction GBP post."
        return body, "binary_yes_no", f"performance up {delta or ''}".strip(), rationale

    if kind == "renewal_due":
        sub = merchant.get("subscription") or {}
        days = payload.get("days_remaining") if payload.get("days_remaining") is not None else sub.get("days_remaining")
        plan = payload.get("plan") or sub.get("plan") or "Pro"
        amount = payload.get("renewal_amount")
        amt_bit = f" (₹{amount:,})" if isinstance(amount, int) else ""
        stats_bit = f" You logged {views:,} views & {calls} calls in the last 30d" if (views is not None and calls is not None) else ""
        body = (
            f"{sal}, your {plan} plan for {biz_name} expires in {days} days{amt_bit}.{stats_bit} — "
            f"renewing before expiry avoids losing GBP post & offer momentum. "
            f"Reply YES and I'll send the renewal link right away."
        )
        rationale = f"Time-sensitive renewal_due ({days}d remaining) anchored on 30d performance so merchant sees concrete ROI."
        return body, "binary_yes_no", f"{plan} expires in {days}d", rationale

    if kind == "winback_eligible":
        days_exp = payload.get("days_since_expiry") or (merchant.get("subscription") or {}).get("days_since_expiry")
        dip = _fmt_pct(payload.get("perf_dip_pct"))
        lapsed = payload.get("lapsed_customers_added_since_expiry")
        parts = []
        if days_exp is not None:
            parts.append(f"{days_exp} days since your plan expired")
        if dip:
            parts.append(f"calls/views moved -{dip}")
        if lapsed:
            parts.append(f"{lapsed} lapsed customers added since expiry")
        summary = ", ".join(parts) or "your profile maintenance is paused"
        body = (
            f"{sal}, quick check-in on {biz_name}{loc_tag}: it's been {summary}. "
            f"Want me to send a 1-step restart checklist with a fresh {catalog_offer or 'service offer'} to bring enquiries back? Reply YES."
        )
        rationale = f"Loss-aversion winback grounded in expiry ({days_exp}d), dip ({dip}), and lapsed count ({lapsed})."
        return body, "binary_yes_no", f"winback after {days_exp}d", rationale

    if kind == "ipl_match_today":
        match = payload.get("match") or "IPL match"
        venue = payload.get("venue") or city
        is_weeknight = payload.get("is_weeknight")
        time_bit = payload.get("match_time_iso") or "tonight"
        time_short = time_bit[11:16] if len(time_bit) >= 16 and "T" in time_bit else time_bit
        if is_weeknight is False:
            advice = (
                f"Weekend match nights often push orders toward delivery at home — better to push "
                f"{offer_str or catalog_offer or 'a delivery combo'} as a delivery-only special instead of heavy dine-in promo."
            )
        else:
            advice = f"Great chance to highlight {offer_str or catalog_offer or 'a quick match-night combo'} for nearby orders before toss."
        body = (
            f"{sal}, heads-up: {match} at {venue} ({time_short}) today. {advice} "
            f"Want me to draft a quick post + WhatsApp blast you can review in 5 min? Reply YES."
        )
        rationale = f"IPL external trigger ({match}) with operator judgment based on weeknight={is_weeknight} and active offer ({offer_str or 'catalog'})."
        return body, "binary_yes_no", f"{match} at {time_short}", rationale

    if kind == "review_theme_emerged":
        theme = (payload.get("theme") or "customer feedback").replace("_", " ")
        occ = payload.get("occurrences_30d")
        quote = payload.get("common_quote")
        occ_bit = f" ({occ} reviews in 30d)" if occ else ""
        quote_bit = f' — e.g. "{quote}"' if quote else ""
        body = (
            f"{sal}, spotted a rising review theme for {biz_name}: {theme}{occ_bit}{quote_bit}. "
            f"A short, honest reply template + one operational note usually keeps rating protected. "
            f"Want me to draft 2 ready-to-post replies? Reply YES."
        )
        rationale = f"Review theme alert citing exact count ({occ}) and quote from merchant feedback."
        return body, "binary_yes_no", f"review theme: {theme}", rationale

    if kind == "milestone_reached":
        metric = (payload.get("metric") or "reviews").replace("_", " ")
        val = payload.get("value_now")
        target = payload.get("milestone_value")
        is_imminent = payload.get("is_imminent")
        if is_imminent and val is not None and target is not None:
            gap = target - val
            hook = f"just {gap} away from {target} {metric} (currently {val})"
        elif val is not None or target is not None:
            hook = f"reached {val or target} {metric}"
        else:
            hook = f"hit a new milestone in {metric}"
        body = (
            f"{sal}, nice milestone at {biz_name}{loc_tag}: you've {hook}. "
            f"A quick thank-you post + review nudge works well right now. Want me to draft it? Reply YES."
        )
        rationale = f"Milestone celebration using verified metric ({val if val is not None else 'placeholder'} vs {target if target is not None else 'target'})."
        return body, "binary_yes_no", hook, rationale

    if kind == "category_seasonal":
        beats = category.get("seasonal_beats") or []
        note = beats[0].get("note") if beats else "seasonal demand shift"
        month_range = beats[0].get("month_range") if beats else "upcoming season"
        body = (
            f"{sal}, seasonal heads-up for {biz_name}{loc_tag} ({month_range}): {note}. "
            f"Featuring {offer_str or catalog_offer or 'a relevant service + price offer'} on GBP early helps capture demand. "
            f"Want me to draft a seasonal post + WhatsApp note? Reply YES."
        )
        rationale = f"Seasonal opportunity grounded in category seasonal_beats ({month_range}) and active offer."
        return body, "binary_yes_no", f"seasonal window ({month_range})", rationale

    if kind == "cde_opportunity":
        item = _find_digest_item(category, trigger)
        title = (item.get("title") if item else None) or "upcoming CDE session"
        source = (item.get("source") if item else None) or "category calendar"
        date_bit = f" ({item.get('date')[:10]})" if (item and item.get("date")) else ""
        credits_bit = f", {item.get('credits')} CDE credits" if (item and item.get("credits")) else ""
        body = (
            f"{sal}, relevant learning opportunity: {title}{date_bit}{credits_bit}. "
            f"{item.get('actionable') if item and item.get('actionable') else 'Worth bookmarking if relevant to your practice.'} "
            f"Want me to send the registration summary? — {source}"
        )
        rationale = f"CDE opportunity citing '{source}' with schedule/credits from category digest."
        return body, "binary_yes_no", title, rationale

    if kind == "gbp_unverified":
        stats_bit = f" ({views:,} views, {calls} calls in 30d)" if (views is not None and calls is not None) else ""
        body = (
            f"{sal}, quick flag: {biz_name}{loc_tag} is still unverified on Google{stats_bit} — "
            f"unverified listings get delayed edits and miss visibility from local searches. "
            f"Want me to walk you through the 5-minute verification checklist? Reply YES."
        )
        rationale = f"Targets unverified GBP signal for {biz_name} with current 30d views/calls."
        return body, "binary_yes_no", "GBP listing unverified", rationale

    if kind == "curious_ask_due":
        body = (
            f"Hi {sal}! Quick check — what service or item has been most asked-for this week at {biz_name}{loc_tag}? "
            f"Tell me in 1 line and I'll turn it into a Google post + WhatsApp reply draft in 5 min."
        )
        rationale = "Curiosity-driven merchant engagement ask with upfront reciprocity (GBP post + WhatsApp reply draft)."
        return body, "open_ended", "most-asked service this week", rationale

    if kind == "active_planning_intent":
        topic = (payload.get("intent_topic") or "new offer").replace("_", " ")
        last_msg = payload.get("merchant_last_message") or ""
        body = (
            f"{sal}, here's a starter draft for your {topic} at {biz_name}{loc_tag} — edit anything you'd like:\n"
            f"• Hook: clear service + price (beats generic % off)\n"
            f"• Offer: {offer_str or catalog_offer or 'starter tier + repeat tier'}\n"
            f"• Distribution: 1 GBP post + WhatsApp note to existing customers\n"
            f"Reply YES and I'll turn this into the exact final copy right now."
        )
        rationale = f"Continues active planning intent ({topic}; last msg: '{last_msg[:60]}') with a concrete editable draft instead of re-qualifying."
        return body, "binary_yes_no", f"draft ready: {topic}", rationale

    if kind == "festival_upcoming":
        festival = payload.get("festival") or "upcoming festival"
        date = payload.get("date") or ""
        days = payload.get("days_until")
        when = f"in {days} days ({date})" if days and date else date or "coming up"
        body = (
            f"{sal}, {festival} is {when} — good moment to prep a {biz_name} campaign around "
            f"{offer_str or catalog_offer or 'a featured service + price offer'}. "
            f"Want me to sketch the offer + GBP post early so it's ready to publish? Reply YES."
        )
        rationale = f"Seasonal festival planning anchor ({festival}, {date}) tied to specific service+price offer."
        return body, "binary_yes_no", f"{festival} {when}", rationale

    if kind == "competitor_opened":
        body = (
            f"{sal}, heads-up: new nearby competition has popped up{loc_tag}. "
            f"Keeping your GBP fresh ({'stale posts flagged' if any('stale_posts' in s for s in signals) else 'recent posts + reviews'}) "
            f"plus your {offer_str or catalog_offer or 'core offer'} helps protect your clicks"
            f"{f' (current CTR {ctr*100:.1f}%)' if ctr is not None else ''}. Want me to draft a visibility post this week? Reply YES."
        )
        rationale = f"Local competition alert anchored on merchant's locality ({locality}) and CTR."
        return body, "binary_yes_no", f"new competitor{loc_tag}", rationale

    if kind == "dormant_with_vera":
        stat_bit = f" ({views:,} views, {calls} calls in 30d)" if (views is not None and calls is not None) else ""
        body = (
            f"{sal}, quick pulse check on {biz_name}{loc_tag}{stat_bit} — haven't caught up in a couple weeks. "
            f"Want a 30-second summary of what changed + 1 quick win you can approve with YES?"
        )
        rationale = "Re-engagement nudge for dormant merchant anchored on their latest 30d views/calls."
        return body, "binary_yes_no", "30-second account pulse check", rationale

    # Generic fallback grounded in real merchant metrics
    stat_parts = []
    if views is not None:
        stat_parts.append(f"{views:,} views")
    if calls is not None:
        stat_parts.append(f"{calls} calls")
    if ctr is not None:
        stat_parts.append(f"CTR {ctr*100:.1f}%")
    stat_str = f" ({', '.join(stat_parts)})" if stat_parts else ""
    body = (
        f"{sal}, quick update for {biz_name}{loc_tag}{stat_str}. "
        f"{f'Your active offer is {offer_str}. ' if offer_str else ''}"
        f"Want me to prepare a quick GBP update based on this? Reply YES."
    )
    rationale = f"Grounded fallback for trigger kind '{kind}' using merchant metrics and active offer."
    return body, "binary_yes_no", kind.replace("_", " "), rationale


def _maybe_llm_polish(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
    draft: str,
) -> Optional[str]:
    """Optionally polish the grounded draft via an LLM API when VERA_USE_LLM=1."""
    if os.environ.get("VERA_USE_LLM") != "1":
        return None

    system = (
        "You are Vera, magicpin's concise WhatsApp engagement assistant. "
        "Rewrite the draft so it sounds natural, human, peer-like, and strictly grounded. "
        "DO NOT invent any number, date, offer, source, or competitor not already in the draft/context. "
        "Respect category voice and taboos. Keep it under 480 characters. Return ONLY the final message text."
    )
    prompt = json.dumps(
        {
            "category_slug": category.get("slug"),
            "voice": category.get("voice"),
            "merchant_name": (merchant.get("identity") or {}).get("name"),
            "merchant_languages": (merchant.get("identity") or {}).get("languages"),
            "trigger_kind": trigger.get("kind"),
            "send_as": "merchant_on_behalf" if customer else "vera",
            "customer_language": (customer.get("identity") or {}).get("language_pref") if customer else None,
            "grounded_draft": draft,
        },
        ensure_ascii=False,
    )

    try:
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if gemini_key:
            model = os.environ.get("VERA_GEMINI_MODEL", "gemini-2.0-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            body = json.dumps({
                "contents": [{"parts": [{"text": f"{system}\n\n{prompt}"}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 240},
            }).encode("utf-8")
            req = urlrequest.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urlrequest.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()

        groq_key = os.environ.get("GROQ_API_KEY")
        if groq_key:
            model = os.environ.get("VERA_GROQ_MODEL", "llama-3.1-8b-instant")
            body = json.dumps({
                "model": model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 240,
            }).encode("utf-8")
            req = urlrequest.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=body,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            )
            with urlrequest.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    return None


def compose_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compose a grounded message dict from the 4 contexts."""
    send_as = "merchant_on_behalf" if customer else "vera"
    kind = trigger.get("kind") or "generic"
    suppression_key = trigger.get("suppression_key") or f"{kind}:{merchant.get('merchant_id', '')}"

    if customer:
        body, cta, hook, rationale = _compose_customer_message(category, merchant, trigger, customer)
        sal = (customer.get("identity", {}) or {}).get("name") or "there"
    else:
        body, cta, hook, rationale = _compose_merchant_message(category, merchant, trigger)
        sal = _salutation(category, merchant)

    polished = _maybe_llm_polish(category, merchant, trigger, customer, body)
    if polished:
        body = polished

    body = _sanitize_taboos(body, category)
    cta_line = body.split(".")[-1].strip() or "Reply YES to continue."
    template_name, template_params = _build_template_meta(kind, send_as, sal, hook, cta_line)

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": rationale,
        "template_name": template_name,
        "template_params": template_params,
    }
