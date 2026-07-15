"""Specialist worker agents: ScheduleAnalyst, RiskBlockerAnalyst, SentimentAnalyst.

Each worker is ONE OpenAI Structured Outputs call (strict:true) over a small,
curated excerpt of noteworthy tasks -- never the full task table. Per
CLAUDE.md's cost-discipline section, "noteworthy" means overdue, red,
critical, blocked (on-hold/not-applicable), or commented -- everything else
is left out of the prompt, since the aggregate counts already live in the
metrics dict the worker also receives.

Excerpts are additionally capped at MAX_EXCERPT_TASKS, ranked by a severity
score, so a much larger plan than these two sample files can't blow up the
prompt size just because more tasks happen to match the noteworthy filter.
"""

import math

import pandas as pd

from llm_client import call_llm
from metrics import BLOCKER_KEYWORDS, CLOSED_STATUSES

MAX_EXCERPT_TASKS = 15

# Shared verbatim across any prompt that discusses task timing (ScheduleAnalyst
# and the orchestrator merge) -- deliberately NOT relied on via "the merge call
# will inherit this from the worker JSON it receives." Each prompt that needs
# this distinction embeds this constant explicitly.
OVERDUE_VS_CRITICAL_AT_RISK_GUARDRAIL = (
    "Terminology -- do not conflate these two distinct conditions:\n"
    "- 'overdue' means end_date has already passed the report date AND the task "
    "is not yet Completed. Only use the word 'overdue' (and phrases like "
    "'overdue by N days') for tasks that actually meet this definition.\n"
    "- 'critical-at-risk' means a critical-path task with zero/low total_float "
    "and negative variance_days against its baseline -- it is already tracking "
    "behind its original baseline even though its current (possibly rescheduled) "
    "end_date has NOT passed yet. This is NOT the same as overdue. Never say a "
    "critical-at-risk task is 'overdue by N days' unless it is separately also in "
    "the overdue bucket. Instead, describe its slippage using variance_days, e.g. "
    "'already tracking 63 days behind its original baseline, though its "
    "rescheduled deadline hasn't passed yet.'\n"
    "- Do not use 'overdue' as a collective adjective for critical-path or "
    "critical-at-risk tasks as a group (e.g. 'these overdue critical tasks') unless "
    "those specific tasks are individually confirmed to be in the overdue bucket. "
    "Critical-at-risk tasks tracking behind baseline are not overdue -- keep the two "
    "groups named separately even when summarizing them together in one sentence."
)


# ---------------------------------------------------------------------------
# Curated task excerpts (deterministic -- no LLM here)
# ---------------------------------------------------------------------------

def _is_open(status) -> bool:
    return status not in CLOSED_STATUSES


def _schedule_severity(row: pd.Series, report_ts: pd.Timestamp) -> float:
    score = 0.0
    if row.get("is_critical"):
        score += 100.0
    end_date = row.get("end_date")
    if pd.notna(end_date) and end_date < report_ts and _is_open(row.get("status")):
        score += 50.0
    if row.get("schedule_health") == "Red":
        score += 25.0
    variance = row.get("variance_days")
    if variance is not None and not (isinstance(variance, float) and math.isnan(variance)):
        score += max(0.0, -variance)  # bigger slip behind baseline -> more severe
    return score


def _risk_severity(row: pd.Series) -> float:
    score = 0.0
    raw_comment = row.get("status_comment")
    comment = raw_comment.lower() if isinstance(raw_comment, str) else ""
    if any(k in comment for k in BLOCKER_KEYWORDS):
        score += 100.0
    if row.get("on_hold"):
        score += 50.0
    if row.get("not_applicable"):
        score += 10.0
    if comment:
        score += 5.0
    return score


def _fmt_date(value):
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def build_schedule_excerpt(df: pd.DataFrame, report_ts: pd.Timestamp,
                           cap: int = MAX_EXCERPT_TASKS) -> list:
    """Tasks that are overdue, red, or critical -- the ScheduleAnalyst's world."""
    tasks = df[~df["is_duplicate_rollup"]]
    overdue = (~tasks["status"].isin(CLOSED_STATUSES)) & tasks["end_date"].notna() & (tasks["end_date"] < report_ts)
    red = tasks["schedule_health"] == "Red"
    critical = tasks["is_critical"] == True  # noqa: E712 -- explicit bool compare reads clearer here
    noteworthy = tasks[overdue | red | critical].copy()
    if noteworthy.empty:
        return []
    noteworthy["_severity"] = noteworthy.apply(lambda r: _schedule_severity(r, report_ts), axis=1)
    top = noteworthy.sort_values("_severity", ascending=False).head(cap)
    return [
        {
            "task_name": row["task_name"],
            "status": row["status"],
            "pct_complete": row["pct_complete"],
            "schedule_health": row["schedule_health"],
            "end_date": _fmt_date(row["end_date"]),
            "baseline_finish": _fmt_date(row["baseline_finish"]),
            "total_float": row["total_float"],
            "variance_days": row["variance_days"],
            "is_critical": bool(row["is_critical"]),
        }
        for _, row in top.iterrows()
    ]


def build_risk_excerpt(df: pd.DataFrame, cap: int = MAX_EXCERPT_TASKS) -> list:
    """Tasks that are on-hold, not-applicable, or carry a status comment."""
    tasks = df[~df["is_duplicate_rollup"]]
    blocked = tasks["on_hold"] | tasks["not_applicable"]
    commented = tasks["status_comment"].notna()
    noteworthy = tasks[blocked | commented].copy()
    if noteworthy.empty:
        return []
    noteworthy["_severity"] = noteworthy.apply(_risk_severity, axis=1)
    top = noteworthy.sort_values("_severity", ascending=False).head(cap)
    return [
        {
            "task_name": row["task_name"],
            "status": row["status"],
            "on_hold": bool(row["on_hold"]),
            "not_applicable": bool(row["not_applicable"]),
            "status_comment": row["status_comment"],
            "assigned_to": row["assigned_to"],
        }
        for _, row in top.iterrows()
    ]


def build_sentiment_excerpt(df: pd.DataFrame, cap: int = MAX_EXCERPT_TASKS) -> list:
    """Free-text status comments only -- SentimentAnalyst reads tone, not numbers."""
    tasks = df[~df["is_duplicate_rollup"]]
    commented = tasks[tasks["status_comment"].notna()].head(cap)
    return [
        {"task_name": row["task_name"], "status": row["status"], "status_comment": row["status_comment"]}
        for _, row in commented.iterrows()
    ]


# ---------------------------------------------------------------------------
# Structured Output schemas (strict: true -- every field in required,
# additionalProperties: false on every object, nested or not)
# ---------------------------------------------------------------------------

SCHEDULE_ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "schedule_verdict": {"type": "string", "enum": ["on_track", "at_risk", "critical"]},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "slippage_summary": {"type": "string"},
    },
    "required": ["schedule_verdict", "evidence", "slippage_summary"],
    "additionalProperties": False,
}

RISK_BLOCKER_ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "blockers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task_name": {"type": "string"},
                    "description": {"type": "string"},
                    "owner": {"type": ["string", "null"]},
                    "days_open": {"type": ["integer", "null"]},
                },
                "required": ["task_name", "description", "owner", "days_open"],
                "additionalProperties": False,
            },
        },
        "emerging_risks": {"type": "array", "items": {"type": "string"}},
        "severity": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["blockers", "emerging_risks", "severity"],
    "additionalProperties": False,
}

SENTIMENT_ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {
            "type": "string",
            "enum": ["positive", "neutral", "cautiously_concerned", "concerned", "negative"],
        },
        "signals": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sentiment", "signals"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Worker calls
# ---------------------------------------------------------------------------

def _schedule_metrics_context(metrics: dict) -> dict:
    variance = {k: v for k, v in metrics["schedule_variance"].items() if k != "worst_tasks"}
    return {
        "project_name": metrics["project_name"],
        "report_date": metrics["report_date"],
        "task_count": metrics["task_count"],
        "status_counts": metrics["status_counts"],
        "pct_complete_avg": metrics["pct_complete_avg"],
        "pct_timeline_elapsed": metrics["pct_timeline_elapsed"],
        "project_start": metrics["project_start"],
        "project_end": metrics["project_end"],
        "overdue_count": metrics["overdue"]["count"],
        "overdue_pct": metrics["overdue"]["pct"],
        "critical_at_risk_count": metrics["critical_at_risk"]["count"],
        "schedule_variance_stats": variance,
    }


def schedule_analyst(metrics: dict, task_excerpt: list, *, mock: bool = False, use_cache: bool = True) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You are ScheduleAnalyst, a specialist in project schedule health. "
                "You are given aggregate schedule metrics and a curated excerpt of the "
                "most noteworthy tasks (overdue, red, and/or critical-path). Cite specific "
                "task names and numbers from the input in your output. Do not invent tasks "
                "or numbers that are not present in the input.\n\n"
                + OVERDUE_VS_CRITICAL_AT_RISK_GUARDRAIL
            ),
        },
        {
            "role": "user",
            "content": _to_json({
                "metrics": _schedule_metrics_context(metrics),
                "noteworthy_tasks": task_excerpt,
            }),
        },
    ]
    return call_llm("schedule_analyst", messages, SCHEDULE_ANALYST_SCHEMA, mock=mock, use_cache=use_cache)


def risk_blocker_analyst(metrics: dict, task_excerpt: list, *, mock: bool = False, use_cache: bool = True) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You are RiskBlockerAnalyst, a specialist in project blockers and risk. "
                "You are given a curated excerpt of on-hold, not-applicable, and commented "
                "tasks, plus known data-quality gaps. Cite specific task names and comment "
                "text from the input. Do not invent tasks or comments that are not present "
                "in the input.\n\n"
                "Definition of 'blocker': ANY task in noteworthy_tasks with a schedule-impacting "
                "signal -- this includes but is not limited to: on_hold=true, a pending "
                "sign-off (e.g. 'yet to receive sign off'), unresolved dependency language "
                "(e.g. 'TBD, depends on X'), or any other comment describing something "
                "blocking progress. A bare on_hold flag with no comment is a weaker signal "
                "than a task whose comment names a concrete blocker -- do not limit "
                "'blockers' to only the on_hold=true rows.\n\n"
                "noteworthy_tasks is already ordered by severity (most severe first). Pull "
                "your blockers list from it in that order, and prioritize tasks with a "
                "concrete blocking comment over bare on_hold/not_applicable flags with no "
                "comment -- do not silently drop the highest-severity, comment-based rows in "
                "favor of lower-severity ones further down the list.\n\n"
                "emerging_risks must be YOUR OWN new risk assessment, derived from analyzing "
                "the tasks in noteworthy_tasks (patterns, concentrations of risk, things not "
                "already captured in the blockers list). known_data_quality_gaps is background "
                "context ONLY, describing known data issues in the input itself -- it is NOT a "
                "source of project risks. Do not copy, restate, or closely paraphrase any "
                "entry from known_data_quality_gaps into emerging_risks."
            ),
        },
        {
            "role": "user",
            "content": _to_json({
                "project_name": metrics["project_name"],
                "report_date": metrics["report_date"],
                "on_hold_count": metrics["on_hold_count"],
                "not_applicable_count": metrics["not_applicable_count"],
                "known_data_quality_gaps": metrics["data_quality_gaps"],
                "noteworthy_tasks": task_excerpt,
            }),
        },
    ]
    return call_llm("risk_blocker_analyst", messages, RISK_BLOCKER_ANALYST_SCHEMA, mock=mock, use_cache=use_cache)


def sentiment_analyst(metrics: dict, task_excerpt: list, *, mock: bool = False, use_cache: bool = True) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You are SentimentAnalyst. You are given the free-text status comments for "
                "a project's noteworthy tasks. Judge the tone of the commentary itself "
                "(urgency, hedging, escalation language or its absence) -- do not judge "
                "overall project health, that's another worker's job.\n\n"
                "Each entry in `signals` must be YOUR interpretation of what a comment (or "
                "pattern across comments) implies about tone -- e.g. what the phrasing "
                "suggests about urgency, who owns the delay, or what's conspicuously absent "
                "(no escalation language despite a real slip). You may quote a short phrase "
                "from a comment as evidence within a signal, but a signal must not be just the "
                "comment text restated verbatim with nothing added. Do not invent comments "
                "that are not present in the input."
            ),
        },
        {
            "role": "user",
            "content": _to_json({
                "project_name": metrics["project_name"],
                "report_date": metrics["report_date"],
                "commented_tasks": task_excerpt,
            }),
        },
    ]
    return call_llm("sentiment_analyst", messages, SENTIMENT_ANALYST_SCHEMA, mock=mock, use_cache=use_cache)


def _to_json(obj) -> str:
    import json
    return json.dumps(obj, default=str)


if __name__ == "__main__":
    import sys

    from parser import load_project_plan
    from metrics import compute_metrics

    path = sys.argv[1] if len(sys.argv) > 1 else "data/S2P Project.xlsx"
    df, _ = load_project_plan(path)
    m = compute_metrics(df, report_date="2026-07-10")
    report_ts = pd.Timestamp(m["report_date"])

    sched = build_schedule_excerpt(df, report_ts)
    risk = build_risk_excerpt(df)
    sent = build_sentiment_excerpt(df)
    print(f"ScheduleAnalyst excerpt: {len(sched)} tasks")
    print(f"RiskBlockerAnalyst excerpt: {len(risk)} tasks")
    print(f"SentimentAnalyst excerpt: {len(sent)} tasks")

    print(schedule_analyst(m, sched, mock=True))
    print(risk_blocker_analyst(m, risk, mock=True))
    print(sentiment_analyst(m, sent, mock=True))
