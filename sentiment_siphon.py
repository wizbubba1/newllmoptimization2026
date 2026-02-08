#!/usr/bin/env python3
"""
Sentiment Siphon - Multi-LLM Sentiment Divergence Pipeline
===========================================================
Queries 3 distinct LLMs via the OpenRouter API to score sentiment
on a target digital asset. Each model independently returns a 0-100
score plus reasoning. The pipeline then analyses consensus/divergence.

Models:
  1. ChatGPT 5.2      (openai/gpt-5.2)
  2. Claude Opus 4.6   (anthropic/claude-opus-4.6)
  3. Gemini 3 Flash    (google/gemini-3-flash-preview)

Setup:
  Create a .env file with:  OPENROUTER_API_KEY=sk-or-...
  Or export the env var directly.

Usage:
  python sentiment_siphon.py              # interactive CLI
  python sentiment_siphon.py --asset BTC  # one-shot query
"""

import json
import os
import re
import sys
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

# ──────────────────────────────────────────────
#  Config
# ──────────────────────────────────────────────

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = [
    {"id": "openai/gpt-5.2",                "label": "ChatGPT 5.2"},
    {"id": "anthropic/claude-opus-4.6",      "label": "Claude Opus 4.6"},
    {"id": "google/gemini-3-flash-preview",  "label": "Gemini 3 Flash"},
]

OUTPUT_DIR = Path(__file__).parent
ENV_FILE = OUTPUT_DIR / ".env"


def load_api_key() -> str:
    """Load OpenRouter API key from env var or .env file."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
                break
    if not key:
        print("ERROR: OPENROUTER_API_KEY not found.")
        print("Set it via:  export OPENROUTER_API_KEY=sk-or-...")
        print("Or create a .env file in the project root.")
        sys.exit(1)
    return key


# ──────────────────────────────────────────────
#  Sentiment prompt builder
# ──────────────────────────────────────────────

def build_sentiment_prompt(asset: str) -> str:
    """Build the prompt sent to each LLM."""
    return f"""You are a crypto market sentiment analyst. Analyse the current market sentiment for {asset}.

Consider all factors you know about: recent price action, macroeconomic conditions, regulatory developments, on-chain metrics, institutional flows, technical indicators, and market psychology.

You MUST respond with ONLY a valid JSON object in this exact format (no markdown, no code fences, no extra text):

{{"score": <integer 0-100>, "confidence": <integer 0-100>, "bias": "<bullish|bearish|neutral>", "reasoning": "<2-3 sentence explanation>"}}

Score scale:
  0  = maximally bearish (expect significant decline)
  25 = bearish
  50 = neutral
  75 = bullish
  100 = maximally bullish (expect significant appreciation)

Respond with ONLY the JSON object."""


# ──────────────────────────────────────────────
#  OpenRouter API caller
# ──────────────────────────────────────────────

def query_openrouter(api_key: str, model_id: str, prompt: str) -> dict:
    """Send a prompt to a model via OpenRouter and return the parsed response."""
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 300,
    }).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/sentiment-siphon",
        "X-Title": "Sentiment Siphon",
    }

    req = Request(OPENROUTER_API_URL, data=payload, headers=headers, method="POST")

    last_err = None
    for attempt in range(4):
        try:
            with urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except (URLError, HTTPError, OSError) as exc:
            last_err = exc
            wait = 2 ** attempt
            print(f"      [retry {attempt+1}/4] {exc} — waiting {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"Failed to query {model_id} after 4 attempts: {last_err}")


def parse_llm_response(raw_response: dict, model_label: str) -> dict:
    """Extract the sentiment JSON from an OpenRouter response."""
    try:
        content = raw_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        return {"error": f"Unexpected response structure from {model_label}",
                "raw": raw_response}

    # Strip markdown code fences if present
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    content = content.strip()

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # Try to extract JSON from surrounding text
        match = re.search(r'\{[^{}]*"score"[^{}]*\}', content)
        if match:
            parsed = json.loads(match.group())
        else:
            return {"error": f"Could not parse JSON from {model_label}",
                    "raw_content": content}

    return {
        "model": model_label,
        "score": int(parsed.get("score", -1)),
        "confidence": int(parsed.get("confidence", -1)),
        "bias": parsed.get("bias", "unknown"),
        "reasoning": parsed.get("reasoning", ""),
    }


# ──────────────────────────────────────────────
#  Pipeline core
# ──────────────────────────────────────────────

def run_pipeline(asset: str, api_key: str) -> dict:
    """Query all 3 LLMs and compute consensus."""
    ts = datetime.now(timezone.utc).isoformat()
    print(f"\n{'='*64}")
    print(f"  Sentiment Siphon v2.0 — LLM-Powered")
    print(f"  Target : {asset}")
    print(f"  Time   : {ts}")
    print(f"{'='*64}")

    prompt = build_sentiment_prompt(asset)
    results = []

    for i, model in enumerate(MODELS, 1):
        print(f"\n[{i}/3] Querying {model['label']} ({model['id']})...")
        try:
            raw = query_openrouter(api_key, model["id"], prompt)
            parsed = parse_llm_response(raw, model["label"])

            if "error" in parsed:
                print(f"      WARNING: {parsed['error']}")
                results.append(parsed)
            else:
                print(f"      Score  : {parsed['score']}/100")
                print(f"      Bias   : {parsed['bias']}")
                print(f"      Conf.  : {parsed['confidence']}%")
                print(f"      Reason : {parsed['reasoning'][:80]}...")
                results.append(parsed)
        except Exception as exc:
            print(f"      ERROR: {exc}")
            results.append({"model": model["label"], "error": str(exc)})

    # Consensus analysis
    valid_scores = [r["score"] for r in results if "score" in r and r["score"] >= 0]

    if len(valid_scores) >= 2:
        mean_score = sum(valid_scores) / len(valid_scores)
        spread = max(valid_scores) - min(valid_scores)
        std_dev = math.sqrt(
            sum((s - mean_score) ** 2 for s in valid_scores) / len(valid_scores)
        )
        consensus_level = (
            "Strong" if spread <= 10 else
            "Moderate" if spread <= 25 else
            "Weak (Divergent)"
        )
    else:
        mean_score = valid_scores[0] if valid_scores else -1
        spread = 0
        std_dev = 0
        consensus_level = "Insufficient data"

    consensus = {
        "mean_score": round(mean_score, 2),
        "spread": spread,
        "std_dev": round(std_dev, 2),
        "consensus_level": consensus_level,
        "valid_responses": len(valid_scores),
    }

    # Display summary
    print(f"\n{'='*64}")
    print(f"  CONSENSUS ANALYSIS")
    print(f"{'='*64}")
    for r in results:
        if "score" in r and r["score"] >= 0:
            print(f"  {r['model']:25s} : {r['score']:3d}/100  ({r['bias']})")
        else:
            print(f"  {r.get('model','???'):25s} : ERROR")
    print(f"{'='*64}")
    print(f"  Mean sentiment : {consensus['mean_score']}/100")
    print(f"  Score spread   : {consensus['spread']} pts")
    print(f"  Std deviation  : {consensus['std_dev']}")
    print(f"  Consensus      : {consensus['consensus_level']}")
    print(f"{'='*64}\n")

    output = {
        "timestamp": ts,
        "asset": asset,
        "models": results,
        "consensus": consensus,
    }

    # Save output
    outfile = OUTPUT_DIR / "sentiment_siphon_output.json"
    with open(outfile, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {outfile}")

    return output


# ──────────────────────────────────────────────
#  Interactive CLI
# ──────────────────────────────────────────────

HELP_TEXT = """
Commands:
  <asset>       Query sentiment for an asset (e.g. BTC, ETH, SOL)
  last          Show last query results
  models        List configured models
  help          Show this help
  quit / exit   Exit the program
"""


def interactive_cli():
    """Run the interactive CLI loop."""
    api_key = load_api_key()

    print("\n" + "=" * 64)
    print("  SENTIMENT SIPHON v2.0 — Interactive Mode")
    print("  Powered by 3 LLMs via OpenRouter")
    print("=" * 64)
    print(HELP_TEXT)

    last_result = None

    while True:
        try:
            user_input = input("siphon> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        elif cmd == "help":
            print(HELP_TEXT)

        elif cmd == "models":
            print("\nConfigured models:")
            for m in MODELS:
                print(f"  - {m['label']:25s} ({m['id']})")
            print()

        elif cmd == "last":
            if last_result is None:
                print("No previous results. Query an asset first.\n")
            else:
                print(json.dumps(last_result, indent=2))
                print()

        else:
            # Treat input as an asset name/ticker
            asset = user_input.upper()
            try:
                last_result = run_pipeline(asset, api_key)
            except Exception as exc:
                print(f"\nPipeline error: {exc}\n")


# ──────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--asset":
        asset = sys.argv[2] if len(sys.argv) > 2 else "BTC"
        api_key = load_api_key()
        run_pipeline(asset, api_key)
    else:
        interactive_cli()
