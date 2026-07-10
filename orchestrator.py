"""Dispatches the three workers concurrently, then merges into one RAG verdict.

Per CLAUDE.md: workers run in parallel (ThreadPoolExecutor) since they're
independent, small-context calls; the orchestrator itself makes exactly ONE
additional call -- the merge -- that receives all three worker JSONs plus the
RAG methodology rules from config.py, and is responsible for conflict
resolution (e.g. schedule metrics look fine but blockers are severe -> AMBER,
not GREEN) and for comparing its verdict against the file's own
Schedule Health / RAG columns.

Never crashes: a worker that fails (after llm_client's one retry) is recorded
in data_gaps and the merge proceeds without it; if the merge call itself
fails, a deterministic fallback verdict is returned instead of raising.
"""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import config
import workers
from llm_client import LLMCallFailed, call_llm

MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "rag_status": {"type": "string", "enum": ["RED", "AMBER", "GREEN"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reasoning": {"type": "string"},
        "top_risks": {"type": "array", "items": {"type": "string"}},
        "data_gaps": {"type": "array", "items": {"type": "string"}},
        "recommended_actions": {"type": "array", "items": {"type": "string"}},
        "comparison_to_pm_reported_health": {"type": "string"},
    },
    "required": [
        "rag_status", "confidence", "reasoning", "top_risks",
        "data_gaps", "recommended_actions", "comparison_to_pm_reported_health",
    ],
    "additionalProperties": False,
}
# NOTE: "blockers" is deliberately NOT in this schema. RiskBlockerAnalyst already
# ranks blockers correctly; letting the merge call regenerate its own list from
# scratch was observed (across 3 real runs) to consistently drop the two
# highest-severity, comment-based blockers in favor of the lower-severity bare
# on-hold ones, and once fabricated a "0% Complete" detail not present in the
# input. run_orchestrator() now builds the final "blockers" field
# deterministically from worker_outputs.risk_blocker_analyst.blockers and the
# model is only asked to reason about that fixed list, not rewrite it.

MERGE_SYSTEM_PROMPT = (
    "You are the orchestrator merge step for a project health report. You receive: "
    "(1) deterministic schedule metrics (aggregate counts only -- no task-level detail "
    "there), (2) two SEPARATE, explicitly labeled task lists: `overdue_tasks` (calendar "
    "deadline already passed) and `critical_at_risk_tasks` (critical-path tasks flagged "
    "at risk, for one of two structurally different reasons -- see `risk_reason` below) "
    "-- every task in each list is tagged with a `category` field matching the list "
    "it's in, and a task is deliberately NOT blended into one shared 'noteworthy' pile: "
    "if a task is genuinely both overdue and critical-at-risk, it appears in both "
    "lists, each occurrence correctly tagged, (3) the file's own PM-reported Schedule "
    "Health / RAG tag tallies, (4) JSON outputs from three specialist workers "
    "(ScheduleAnalyst, RiskBlockerAnalyst, SentimentAnalyst) -- some may be missing "
    "if that worker's call failed, (5) a fixed, already-ranked `known_blockers` list, "
    "(6) the RAG methodology rules to apply. "
    "Produce ONE final verdict. Your reasoning MUST cite specific task names and "
    "numbers from the inputs, MUST explicitly say how you resolved any conflict "
    "between the workers' signals (e.g. schedule metrics look fine but blockers are "
    "severe), and MUST state whether your verdict agrees or disagrees with the "
    "PM-reported tags and why.\n\n"
    "When naming a specific task, use the category label from its list. Never "
    "describe a task from critical_at_risk_tasks as overdue, or as an example of the "
    "overdue count, unless that same task_name also appears in overdue_tasks.\n\n"
    "Every entry in critical_at_risk_tasks also carries a `risk_reason`, and you MUST "
    "describe each task according to its own risk_reason, not a generic story:\n"
    "- risk_reason 'behind_baseline' -- there is real variance/float/baseline evidence "
    "of slippage (negative variance_days, negative total_float, or a baseline_finish "
    "already in the past). You may describe this task as tracking behind its baseline "
    "and cite the specific variance/float number.\n"
    "- risk_reason 'overdue_zero_float_no_baseline' -- there is NO variance or baseline "
    "data recorded for this task at all (variance_days and baseline_finish are both "
    "null). NEVER say this task is 'tracking behind baseline' or cite a slippage figure "
    "for it -- there is no figure to cite. The correct description is that it is a "
    "critical, zero-float task already past its deadline, with no baseline recorded to "
    "measure slippage against.\n\n"
    "`known_blockers` is FIXED CONTEXT, not something for you to regenerate: it is "
    "already correctly ranked and will be attached to your output verbatim after "
    "this call returns. Your job is to explain, in `reasoning` (and in `top_risks` / "
    "`recommended_actions` where relevant), how these known blockers affect the RAG "
    "verdict -- do NOT produce your own separate blocker list, do NOT invent details "
    "(percent complete, dates, etc.) about them beyond what's given.\n\n"
    + workers.OVERDUE_VS_CRITICAL_AT_RISK_GUARDRAIL
)


def _rag_methodology_text() -> str:
    t = config.RAG_THRESHOLDS
    return (
        "RAG methodology (apply these rules; do not invent new ones):\n"
        f"- RED if: a critical-path task is overdue, OR schedule variance is worse than "
        f"{t['variance_red_pct']}% of remaining duration, OR there is a hard blocker with "
        f"no owner/date, OR a key sign-off is overdue by more than {t['signoff_grace_days']} days.\n"
        f"- AMBER if: variance is between {t['variance_amber_pct']}% and {t['variance_red_pct']}% "
        "of remaining duration, OR milestones are slipping but recoverable, OR a sign-off is "
        "pending but still within the grace period, OR data gaps prevent a confident GREEN.\n"
        "- GREEN if: on/ahead of baseline, no critical-path tasks overdue, no open blockers.\n"
        "- Assumption: no budget/cost data exists in these plans -- this verdict is schedule- "
        "and risk-based only, not budget-based."
    )


def _pm_reported_rag_summary(df: pd.DataFrame) -> dict:
    tasks = df[~df["is_duplicate_rollup"]]
    summary = {"schedule_health_counts": tasks["schedule_health"].value_counts(dropna=False).to_dict()}
    if tasks["rag_explicit"].notna().any():
        summary["explicit_rag_column_counts"] = tasks["rag_explicit"].value_counts(dropna=False).to_dict()
    return summary


def _merge_metrics_context(metrics: dict) -> dict:
    """Aggregate counts only. Task-level detail for overdue/critical-at-risk is
    presented separately (see _categorized_task_lists) as two explicitly labeled
    lists, not blended in here, so the merge model can't lose the distinction by
    reading them out of a single mixed pile."""
    out = {k: v for k, v in metrics.items() if k not in ("duplicate_rollup_rows",)}
    out["overdue"] = {k: v for k, v in metrics["overdue"].items() if k != "tasks"}
    out["critical_at_risk"] = {k: v for k, v in metrics["critical_at_risk"].items() if k != "tasks"}
    return out


def _categorized_task_lists(metrics: dict) -> tuple:
    """Two separate, explicitly labeled task lists -- NOT a shared 'noteworthy'
    pile -- each task tagged with the category matching the list it's in. A task
    genuinely in both buckets appears in both lists, correctly tagged each time."""
    overdue_tasks = [dict(t, category="overdue") for t in metrics["overdue"]["tasks"]]
    critical_at_risk_tasks = [dict(t, category="critical_at_risk") for t in metrics["critical_at_risk"]["tasks"]]
    return overdue_tasks, critical_at_risk_tasks


def _format_blockers(risk_blockers: list) -> list:
    """Deterministically render RiskBlockerAnalyst's already-ranked blocker
    objects into the plain-string form the final report uses. No LLM
    involved -- this is exactly what the merge call used to be asked to
    regenerate (and got wrong)."""
    lines = []
    for b in risk_blockers:
        line = b["task_name"]
        if b.get("description"):
            line += f" -- {b['description']}"
        extras = []
        if b.get("owner"):
            extras.append(f"owner: {b['owner']}")
        if b.get("days_open") is not None:
            extras.append(f"{b['days_open']}d open")
        if extras:
            line += f" ({'; '.join(extras)})"
        lines.append(line)
    return lines


def _run_workers_concurrently(df: pd.DataFrame, metrics: dict, report_ts: pd.Timestamp,
                               mock: bool, use_cache: bool) -> tuple:
    schedule_excerpt = workers.build_schedule_excerpt(df, report_ts)
    risk_excerpt = workers.build_risk_excerpt(df)
    sentiment_excerpt = workers.build_sentiment_excerpt(df)

    call_fns = {
        "schedule_analyst": lambda: workers.schedule_analyst(metrics, schedule_excerpt, mock=mock, use_cache=use_cache),
        "risk_blocker_analyst": lambda: workers.risk_blocker_analyst(metrics, risk_excerpt, mock=mock, use_cache=use_cache),
        "sentiment_analyst": lambda: workers.sentiment_analyst(metrics, sentiment_excerpt, mock=mock, use_cache=use_cache),
    }

    results, failures = {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        future_to_name = {pool.submit(fn): name for name, fn in call_fns.items()}
        for future in as_completed(future_to_name):
            name = future_to_name[future]
            try:
                results[name] = future.result()
            except LLMCallFailed as exc:
                failures[name] = str(exc)

    return results, failures


def _degraded_merge_result(metrics: dict, worker_results: dict, worker_failures: dict,
                            formatted_blockers: list, merge_error: Exception) -> dict:
    """Fallback if the merge call itself fails after llm_client's retry.
    Deterministic-only verdict so the pipeline never crashes."""
    overdue_pct = metrics["overdue"]["pct"] or 0.0
    critical_at_risk = metrics["critical_at_risk"]["count"]
    rag_status = "AMBER" if (critical_at_risk > 0 or overdue_pct > 0.1) else "GREEN"

    data_gaps = list(metrics["data_quality_gaps"])
    data_gaps.append(f"merge call failed after retry, falling back to a deterministic-only verdict: {merge_error}")
    for name, err in worker_failures.items():
        data_gaps.append(f"{name} call failed: {err}")

    return {
        "rag_status": rag_status,
        "confidence": "low",
        "reasoning": (
            f"The LLM merge call failed, so this verdict is deterministic-only: "
            f"{critical_at_risk} critical-path task(s) at risk and "
            f"{metrics['overdue']['count']} overdue task(s) "
            f"({overdue_pct:.1%}) drove a {rag_status} classification. Worker outputs "
            f"available: {sorted(worker_results.keys()) or 'none'}."
        ),
        "top_risks": [f"{critical_at_risk} critical-path task(s) at risk", f"{metrics['overdue']['count']} overdue task(s)"],
        "blockers": formatted_blockers,
        "data_gaps": data_gaps,
        "recommended_actions": ["Re-run the merge call once the underlying failure is resolved."],
        "comparison_to_pm_reported_health": "Not computed -- merge call failed before this comparison could be made.",
    }


def run_orchestrator(df: pd.DataFrame, metrics: dict, *, mock: bool = False, use_cache: bool = True,
                      parse_warnings: list = None) -> dict:
    """Run the three workers concurrently, then one merge call. Always returns
    a dict matching MERGE_SCHEMA's shape -- never raises."""
    report_ts = pd.Timestamp(metrics["report_date"])
    worker_results, worker_failures = _run_workers_concurrently(df, metrics, report_ts, mock, use_cache)

    merge_metrics = _merge_metrics_context(metrics)
    if parse_warnings:
        merge_metrics = dict(merge_metrics)
        merge_metrics["data_quality_gaps"] = list(merge_metrics["data_quality_gaps"]) + list(parse_warnings)

    # Deterministic, not model-generated: see the NOTE by MERGE_SCHEMA. Falls
    # back to metrics.py's own curated blockers (task_name only) if
    # RiskBlockerAnalyst's call failed.
    if "risk_blocker_analyst" in worker_results:
        formatted_blockers = _format_blockers(worker_results["risk_blocker_analyst"]["blockers"])
    else:
        formatted_blockers = [b.get("task_name", "unknown") for b in metrics["blockers"]]

    overdue_tasks, critical_at_risk_tasks = _categorized_task_lists(metrics)

    merge_input = {
        "metrics": merge_metrics,
        "overdue_tasks": overdue_tasks,
        "critical_at_risk_tasks": critical_at_risk_tasks,
        "pm_reported_rag": _pm_reported_rag_summary(df),
        "worker_outputs": worker_results,
        "worker_failures": worker_failures,
        "known_blockers": formatted_blockers,
        "rag_methodology": _rag_methodology_text(),
    }
    messages = [
        {"role": "system", "content": MERGE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(merge_input, default=str)},
    ]

    try:
        merged = call_llm("merge", messages, MERGE_SCHEMA, mock=mock, use_cache=use_cache)
    except LLMCallFailed as exc:
        merged = _degraded_merge_result(metrics, worker_results, worker_failures, formatted_blockers, exc)

    merged["blockers"] = formatted_blockers

    for name, err in worker_failures.items():
        note = f"{name} call failed: {err}"
        if note not in merged["data_gaps"]:
            merged["data_gaps"].append(note)

    return merged


if __name__ == "__main__":
    import sys

    from parser import load_project_plan
    from metrics import compute_metrics

    path = sys.argv[1] if len(sys.argv) > 1 else "data/S2P Project.xlsx"
    df, parse_warnings = load_project_plan(path)
    m = compute_metrics(df, report_date="2026-07-10")
    result = run_orchestrator(df, m, mock=True, parse_warnings=parse_warnings)
    print(json.dumps(result, indent=2))
