"""OpenAI API wrapper: disk cache, mock mode, retries, usage log.

Every LLM call in this project (workers.py's three specialists, the
orchestrator merge, and the monthly synthesis) goes through `call_llm()`.
See CLAUDE.md's "Cost discipline" section for the contract this implements:
disk cache keyed on (model, messages, schema), --mock support via
tests/fixtures/, one retry on failure, and per-run token/cost accounting.
"""

import hashlib
import json
import os
import time

from dotenv import load_dotenv

import config

load_dotenv()

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "tests", "fixtures")

# Maps a specific call's role_name to the config.py MODELS/MAX_TOKENS key that
# governs it. The weekly worker specialists (and the two monthly-synthesis
# specialists, TrendAnalyst/RecommendationsAnalyst) all share the "worker"
# budget; "merge" and "synthesis" are their own keys, one per pipeline's final
# combine call. Any role_name not listed here is assumed to already be a valid
# MODELS/MAX_TOKENS key (e.g. calling with "worker" directly).
CALL_KIND = {
    "schedule_analyst": "worker",
    "risk_blocker_analyst": "worker",
    "sentiment_analyst": "worker",
    "merge": "merge",
    "trend_analyst": "worker",
    "recommendations_analyst": "worker",
    "synthesis": "synthesis",
}

# Approximate public per-token pricing for cost estimation only -- update
# here if the model in config.py MODELS changes or pricing changes.
PRICING_PER_1K_TOKENS = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
}


class LLMCallFailed(Exception):
    """Raised when a real API call fails on both the initial attempt and the
    one retry. Callers (workers.py, orchestrator.py) are expected to catch
    this, note a data_gaps entry for the failed role, and let the report
    proceed without that worker's input -- llm_client itself does not decide
    how to degrade, it only fails loudly and predictably instead of hanging
    or silently returning garbage.
    """


_usage_log = []  # list of per-call dicts, accumulated for the run


def _resolve(role_name: str) -> tuple:
    call_kind = CALL_KIND.get(role_name, role_name)
    model = config.MODELS[call_kind]
    max_tokens = config.MAX_TOKENS[call_kind]
    return call_kind, model, max_tokens


def _cache_key(model: str, messages: list, json_schema: dict) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "schema": json_schema},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_fixture(role_name: str) -> dict:
    path = os.path.join(FIXTURES_DIR, f"{role_name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"--mock requested for role '{role_name}' but no fixture found at {path}"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _record_usage(role_name: str, call_kind: str, model: str, source: str,
                   prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
    rates = PRICING_PER_1K_TOKENS.get(model, {"input": 0.0, "output": 0.0})
    cost = (prompt_tokens / 1000) * rates["input"] + (completion_tokens / 1000) * rates["output"]
    _usage_log.append({
        "role_name": role_name,
        "call_kind": call_kind,
        "model": model,
        "source": source,  # "api" | "cache" | "mock"
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_usd": round(cost, 6),
    })


def _call_openai_api(model: str, messages: list, json_schema: dict, max_tokens: int,
                      role_name: str):
    """One raw attempt at the API call. Raises on any failure (network,
    API error, or a response that isn't valid JSON) -- retry/degrade handling
    lives in call_llm(), not here."""
    from openai import OpenAI  # imported lazily so --mock/tests never need a key

    client = OpenAI()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": role_name, "strict": True, "schema": json_schema},
        },
    )
    content = json.loads(response.choices[0].message.content)
    usage = response.usage
    return content, usage.prompt_tokens, usage.completion_tokens


def call_llm(role_name: str, messages: list, json_schema: dict, *,
             mock: bool = False, use_cache: bool = True) -> dict:
    """Make one structured-output LLM call for `role_name`.

    - mock=True: returns tests/fixtures/{role_name}.json, zero API calls.
    - use_cache=True (default): a disk-cache hit on
      sha256(model + messages + schema) skips the API entirely.
    - Otherwise calls the OpenAI API, retrying once on any failure (API
      error or a non-JSON response); raises LLMCallFailed if both attempts
      fail.
    """
    call_kind, model, max_tokens = _resolve(role_name)

    if mock:
        content = _load_fixture(role_name)
        _record_usage(role_name, call_kind, model, source="mock")
        return content

    cache_key = _cache_key(model, messages, json_schema)
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.json")

    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        _record_usage(role_name, call_kind, model, source="cache")
        return cached["content"]

    last_error = None
    for attempt in range(2):
        try:
            content, prompt_tokens, completion_tokens = _call_openai_api(
                model, messages, json_schema, max_tokens, role_name
            )
            _record_usage(role_name, call_kind, model, source="api",
                          prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            if use_cache:
                os.makedirs(CACHE_DIR, exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"content": content, "prompt_tokens": prompt_tokens,
                               "completion_tokens": completion_tokens}, f)
            return content
        except Exception as exc:  # noqa: BLE001 -- deliberately broad: API errors,
            # timeouts, and json.JSONDecodeError on a malformed response all
            # get the same one-retry treatment.
            last_error = exc
            if attempt == 0:
                time.sleep(0.5)
                continue

    raise LLMCallFailed(f"{role_name} failed after 1 retry: {last_error}") from last_error


def get_usage_summary() -> dict:
    """Per-run totals across every call_llm() invocation so far."""
    api_calls = [c for c in _usage_log if c["source"] == "api"]
    return {
        "calls": list(_usage_log),
        "api_calls": len(api_calls),
        "cache_hits": sum(1 for c in _usage_log if c["source"] == "cache"),
        "mock_calls": sum(1 for c in _usage_log if c["source"] == "mock"),
        "prompt_tokens": sum(c["prompt_tokens"] for c in api_calls),
        "completion_tokens": sum(c["completion_tokens"] for c in api_calls),
        "total_tokens": sum(c["total_tokens"] for c in api_calls),
        "estimated_cost_usd": round(sum(c["cost_usd"] for c in api_calls), 6),
    }


def print_usage_summary() -> None:
    s = get_usage_summary()
    print("-" * 60)
    print("LLM usage this run:")
    print(f"  API calls: {s['api_calls']}   cache hits: {s['cache_hits']}   mock calls: {s['mock_calls']}")
    print(f"  tokens: {s['prompt_tokens']} prompt + {s['completion_tokens']} completion "
          f"= {s['total_tokens']} total")
    print(f"  estimated cost: ${s['estimated_cost_usd']:.6f}")
    print("-" * 60)


if __name__ == "__main__":
    # Demonstrates --mock working end to end for all four fixtures without
    # any network access or API key.
    demo_schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    for role in ["schedule_analyst", "risk_blocker_analyst", "sentiment_analyst", "merge"]:
        result = call_llm(role, messages=[{"role": "user", "content": "demo"}],
                           json_schema=demo_schema, mock=True)
        print(f"[{role}] -> {list(result.keys())}")
    print_usage_summary()
