#!/usr/bin/env python3
"""Generate submission.jsonl for the 30 canonical (merchant, trigger) test pairs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from bot import compose

ROOT = Path(__file__).parent.resolve()
DATASET_DIR = ROOT / "dataset"
EXPANDED_DIR = ROOT / "expanded"
OUTPUT_PATH = ROOT / "submission.jsonl"


def ensure_expanded() -> None:
    if (EXPANDED_DIR / "test_pairs.json").exists():
        return
    subprocess.run(
        [
            sys.executable,
            str(DATASET_DIR / "generate_dataset.py"),
            "--seed-dir",
            str(DATASET_DIR),
            "--out",
            str(EXPANDED_DIR),
        ],
        check=True,
    )


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ensure_expanded()
    pairs = _load_json(EXPANDED_DIR / "test_pairs.json")["pairs"]
    rows = []
    for pair in pairs:
        merchant = _load_json(EXPANDED_DIR / "merchants" / f"{pair['merchant_id']}.json")
        category = _load_json(EXPANDED_DIR / "categories" / f"{merchant['category_slug']}.json")
        trigger = _load_json(EXPANDED_DIR / "triggers" / f"{pair['trigger_id']}.json")
        cid = pair.get("customer_id")
        customer = (
            _load_json(EXPANDED_DIR / "customers" / f"{cid}.json")
            if cid
            else None
        )
        out = compose(category, merchant, trigger, customer)
        rows.append({
            "test_id": pair["test_id"],
            "body": out["body"],
            "cta": out["cta"],
            "send_as": out["send_as"],
            "suppression_key": out["suppression_key"],
            "rationale": out["rationale"],
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} test compositions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
