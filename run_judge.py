#!/usr/bin/env python3
"""Run magicpin's judge_simulator against a local Vera bot server using env credentials."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import requests

import judge_simulator as js


class PacedGroqProvider(js.LLMProvider):
    """Groq provider using requests (avoids urllib 403) with gentle request pacing."""

    def __init__(self, api_key: str, model: str = "openai/gpt-oss-120b", min_interval_s: float = 2.0):
        self.api_key = api_key
        self.model = model
        self.min_interval_s = min_interval_s
        self._last_call = 0.0

    def name(self) -> str:
        return f"Groq ({self.model})"

    def complete(self, prompt: str, system: str | None = None) -> str:
        wait = self.min_interval_s - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        self._last_call = time.time()
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 1200,
            },
            timeout=45,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def main() -> int:
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not groq_key:
        print("GROQ_API_KEY is not set in environment.")
        return 1

    model = os.environ.get("JUDGE_GROQ_MODEL", "openai/gpt-oss-120b")
    scenario = sys.argv[1] if len(sys.argv) > 1 else "all"
    port = 8088
    js.BOT_URL = f"http://127.0.0.1:{port}"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "bot:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        client = js.BotClient(js.BOT_URL)
        ready = False
        for _ in range(30):
            data, err, _ = client.healthz()
            if not err and data:
                ready = True
                break
            time.sleep(0.25)
        if not ready:
            print("Failed to start local bot server.")
            return 1

        llm = PacedGroqProvider(groq_key, model=model, min_interval_s=2.5)
        judge = js.JudgeSimulator(llm)
        ok = judge.run(scenario)
        if scenario == "all":
            # Reset state via /v1/teardown before running phase2_short on a clean slate
            requests.post(f"{js.BOT_URL}/v1/teardown", timeout=5)
            print("\n=== RUNNING PHASE 2 SHORT SCORING ===")
            judge_p2 = js.JudgeSimulator(llm)
            ok2 = judge_p2.run("phase2_short")
            return 0 if (ok and ok2) else 1
        return 0 if ok else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
