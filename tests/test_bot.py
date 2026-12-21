"""End-to-end tests for the Vera AI challenge bot."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import bot

ROOT = Path(__file__).parent.parent
DATASET = ROOT / "dataset"


def _load_seed_dataset():
    cats = {}
    for f in (DATASET / "categories").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        cats[d["slug"]] = d
    merchants = {m["merchant_id"]: m for m in json.loads((DATASET / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]}
    customers = {c["customer_id"]: c for c in json.loads((DATASET / "customers_seed.json").read_text(encoding="utf-8"))["customers"]}
    triggers = {t["id"]: t for t in json.loads((DATASET / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]}
    return cats, merchants, customers, triggers


def _fresh_client() -> TestClient:
    bot.STATE.teardown()
    return TestClient(bot.app)


def test_healthz_and_metadata():
    client = _fresh_client()
    r = client.get("/v1/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}

    m = client.get("/v1/metadata")
    assert m.status_code == 200
    assert "team_name" in m.json()
    assert "model" in m.json()


def test_context_idempotency_and_version_bump():
    client = _fresh_client()
    cats, merchants, _, _ = _load_seed_dataset()

    r1 = client.post("/v1/context", json={
        "scope": "category",
        "context_id": "dentists",
        "version": 1,
        "payload": cats["dentists"],
        "delivered_at": "2026-04-26T10:00:00Z",
    })
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True

    # Same version -> 409 stale_version
    r_dup = client.post("/v1/context", json={
        "scope": "category",
        "context_id": "dentists",
        "version": 1,
        "payload": cats["dentists"],
        "delivered_at": "2026-04-26T10:00:01Z",
    })
    assert r_dup.status_code == 409
    assert r_dup.json()["reason"] == "stale_version"
    assert r_dup.json()["current_version"] == 1

    # Invalid scope -> 400
    r_bad = client.post("/v1/context", json={
        "scope": "invalid",
        "context_id": "x",
        "version": 1,
        "payload": {},
        "delivered_at": "2026-04-26T10:00:01Z",
    })
    assert r_bad.status_code == 400

    # Higher version -> 200 atomic replace
    updated_merchant = json.loads(json.dumps(merchants["m_001_drmeera_dentist_delhi"]))
    client.post("/v1/context", json={
        "scope": "merchant",
        "context_id": "m_001_drmeera_dentist_delhi",
        "version": 1,
        "payload": updated_merchant,
        "delivered_at": "2026-04-26T10:00:00Z",
    })
    updated_merchant["performance"]["views"] = 9999
    r_v2 = client.post("/v1/context", json={
        "scope": "merchant",
        "context_id": "m_001_drmeera_dentist_delhi",
        "version": 2,
        "payload": updated_merchant,
        "delivered_at": "2026-04-26T10:05:00Z",
    })
    assert r_v2.status_code == 200
    assert bot.STATE.get_context("merchant", "m_001_drmeera_dentist_delhi")["performance"]["views"] == 9999


def test_tick_composition_dedup_and_customer_facing():
    client = _fresh_client()
    cats, merchants, customers, triggers = _load_seed_dataset()
    for slug, c in cats.items():
        client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": c})
    for mid, m in merchants.items():
        client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m})
    for cid, cust in customers.items():
        client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "payload": cust})

    t_research = triggers["trg_001_research_digest_dentists"]
    t_recall = triggers["trg_003_recall_due_priya"]
    client.post("/v1/context", json={"scope": "trigger", "context_id": t_research["id"], "version": 1, "payload": t_research})
    client.post("/v1/context", json={"scope": "trigger", "context_id": t_recall["id"], "version": 1, "payload": t_recall})

    # Tick 1 fires higher-urgency recall trigger first (urgency 3 > 2), max 1 per merchant per tick
    tick1 = client.post("/v1/tick", json={"now": "2026-04-26T10:30:00Z", "available_triggers": [t_research["id"], t_recall["id"]]})
    assert tick1.status_code == 200
    a1 = tick1.json()["actions"]
    assert len(a1) == 1
    assert a1[0]["trigger_id"] == t_recall["id"]
    assert a1[0]["send_as"] == "merchant_on_behalf"
    assert "Priya" in a1[0]["body"]
    assert "299" in a1[0]["body"]

    # Tick 2 fires the remaining research digest trigger
    tick2 = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": [t_research["id"], t_recall["id"]]})
    a2 = tick2.json()["actions"]
    assert len(a2) == 1
    assert a2[0]["trigger_id"] == t_research["id"]
    assert a2[0]["send_as"] == "vera"
    assert "JIDA" in a2[0]["body"]
    assert "Dr. Meera" in a2[0]["body"]

    # Tick 3 returns empty (both suppressed)
    tick3 = client.post("/v1/tick", json={"now": "2026-04-26T10:40:00Z", "available_triggers": [t_research["id"], t_recall["id"]]})
    assert tick3.json()["actions"] == []


def test_reply_auto_reply_hell_cross_conversation():
    client = _fresh_client()
    auto_msg = "Thank you for contacting us! Our team will respond shortly."
    actions = []
    for i in range(1, 5):
        r = client.post("/v1/reply", json={
            "conversation_id": f"conv_auto_{i}",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": auto_msg,
            "turn_number": i + 1,
        })
        assert r.status_code == 200
        actions.append(r.json()["action"])
    assert actions[0] == "wait"
    assert "end" in actions[1:]


def test_reply_intent_transition_switches_to_action():
    client = _fresh_client()
    cats, merchants, _, _ = _load_seed_dataset()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cats["dentists"]})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": merchants["m_001_drmeera_dentist_delhi"]})

    r = client.post("/v1/reply", json={
        "conversation_id": "conv_intent_1",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "from_role": "merchant",
        "message": "Ok lets do it. Whats next?",
        "turn_number": 2,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["action"] == "send"
    body_lower = data["body"].lower()
    assert any(w in body_lower for w in ["done", "draft", "confirm", "proceed", "next"])
    assert not any(w in body_lower for w in ["would you", "do you", "can you tell", "what if", "how about"])


def test_reply_hostile_and_curveball():
    client = _fresh_client()
    r_hostile = client.post("/v1/reply", json={
        "conversation_id": "conv_hostile",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "from_role": "merchant",
        "message": "Stop messaging me. This is useless spam.",
        "turn_number": 2,
    })
    assert r_hostile.status_code == 200
    assert r_hostile.json()["action"] == "end"

    r_curve = client.post("/v1/reply", json={
        "conversation_id": "conv_curve",
        "merchant_id": "m_002_bharat_dentist_mumbai",
        "from_role": "merchant",
        "message": "Btw can you also help me file my GST this month?",
        "turn_number": 2,
    })
    assert r_curve.status_code == 200
    assert r_curve.json()["action"] == "send"
    assert "ca" in r_curve.json()["body"].lower() or "outside" in r_curve.json()["body"].lower()


def test_compose_direct_contract_all_seed_triggers():
    cats, merchants, customers, triggers = _load_seed_dataset()
    for tid, trg in triggers.items():
        m = merchants[trg["merchant_id"]]
        c = cats[m["category_slug"]]
        cust = customers.get(trg["customer_id"]) if trg.get("customer_id") else None
        out = bot.compose(c, m, trg, cust)
        for key in ("body", "cta", "send_as", "suppression_key", "rationale"):
            assert key in out, f"Missing {key} for {tid}"
        assert out["body"].strip(), f"Empty body for {tid}"
        assert out["send_as"] == ("merchant_on_behalf" if cust else "vera")
        for taboo in ("guaranteed", "100% safe", "completely cure", "miracle"):
            assert taboo not in out["body"].lower(), f"Taboo '{taboo}' leaked in {tid}"


def test_submission_jsonl_quality():
    sub_path = ROOT / "submission.jsonl"
    assert sub_path.exists()
    lines = [json.loads(line) for line in sub_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 30
    for row in lines:
        body = row["body"]
        assert "None" not in body, f"Leaked 'None' in {row['test_id']}: {body}"
        assert "since your last visit" not in body.lower().replace("it's been a while since your last visit", ""), f"Duplicate 'since' in {row['test_id']}: {body}"
