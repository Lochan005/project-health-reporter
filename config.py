"""Central configuration: model routing, RAG thresholds, token caps."""

MODELS = {
    "worker": "gpt-4o-mini",
    "merge": "gpt-4o-mini",
    "synthesis": "gpt-4o-mini",
}

# RAG methodology thresholds (see docs/methodology.md for full rationale)
RAG_THRESHOLDS = {
    "variance_amber_pct": -3,   # variance -3% to -10% of remaining duration -> AMBER
    "variance_red_pct": -10,    # worse than -10% -> RED
    "signoff_grace_days": 5,    # sign-off overdue beyond this -> RED
}

MAX_TOKENS = {
    "worker": 600,
    "merge": 1000,
    "synthesis": 1500,
}
