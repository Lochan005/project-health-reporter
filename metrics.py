"""Deterministic schedule/health metrics computed from a normalized project plan.

Pure pandas/Python -- no LLM calls (see CLAUDE.md's deterministic layer).
Accepts a `report_date` so the same plan can be analyzed "as of" different
dates for simulated weekly runs.

Duplicate-rollup rows (parser.py's `is_duplicate_rollup`) are parent-echo
duplicates, not distinct tasks -- the same task name recurring within its own
outline branch (e.g. a phase whose sole child restates the phase's name).
They are EXCLUDED from every aggregate/rollup computed here (status counts,
% complete, overdue counts, variance stats, milestone roll-ups, ...) so they
can't double-count. They are kept in the raw frame and surfaced separately
(`duplicate_rollup_rows`) for traceability.

Documented scope note: the only exclusion made here is duplicate-rollup
echoes. Phase/summary rows at higher Ancestors levels are otherwise treated
like any other row in the aggregates below -- distinguishing true leaf tasks
from rollup/summary rows would require a separate hierarchy-aware pass and
is out of scope for this module.
"""

import math
from datetime import date, datetime

import pandas as pd

from config import RAG_THRESHOLDS

CLOSED_STATUSES = {"Completed", "Not Applicable"}

# Fields where a duplicate-rollup row silently inheriting a null instead of
# its sibling's value would hide real signal (RAG color, status, progress).
DEDUP_GAP_CHECK_COLUMNS = ["schedule_health", "status", "pct_complete", "total_float", "variance_days"]

BLOCKER_KEYWORDS = ["sign off", "signoff", "tbd", "blocked", "pending", "yet to"]


def _to_report_timestamp(report_date) -> pd.Timestamp:
    if report_date is None:
        return pd.Timestamp.now().normalize()
    return pd.Timestamp(report_date).normalize()


def _task_ref(row: pd.Series) -> dict:
    """Small excerpt of a task row for inclusion in metrics output lists."""
    return {
        "task_name": row.get("task_name"),
        "status": row.get("status"),
        "pct_complete": row.get("pct_complete"),
        "schedule_health": row.get("schedule_health"),
        "end_date": _fmt_date(row.get("end_date")),
        "baseline_finish": _fmt_date(row.get("baseline_finish")),
        "total_float": row.get("total_float"),
        "variance_days": row.get("variance_days"),
        "is_critical": row.get("is_critical"),
        "assigned_to": row.get("assigned_to"),
    }


def _fmt_date(value):
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _dedup_gap_warnings(df: pd.DataFrame) -> list:
    """For duplicate-rollup rows missing a field a sibling in the same
    name-group carries, log a data-quality gap instead of leaving it null."""
    gaps = []
    dup = df[df["is_duplicate_rollup"]]
    if dup.empty:
        return gaps
    for name, group in dup.groupby("task_name"):
        for col in DEDUP_GAP_CHECK_COLUMNS:
            if col not in group.columns:
                continue
            present = group[col].dropna()
            missing_count = group[col].isna().sum()
            if missing_count and len(present):
                sibling_value = present.iloc[0]
                if hasattr(sibling_value, "item"):
                    sibling_value = sibling_value.item()
                gaps.append(
                    f"duplicate-rollup group '{name}': {missing_count} row(s) missing "
                    f"'{col}' while a sibling occurrence carries {sibling_value!r} "
                    f"-- left null, not backfilled"
                )
    return gaps


def _overdue_tasks(tasks: pd.DataFrame, report_ts: pd.Timestamp) -> pd.DataFrame:
    open_mask = ~tasks["status"].isin(CLOSED_STATUSES)
    has_end = tasks["end_date"].notna()
    return tasks[open_mask & has_end & (tasks["end_date"] < report_ts)]


def _critical_at_risk_tasks(tasks: pd.DataFrame, report_ts: pd.Timestamp) -> pd.DataFrame:
    """Critical tasks at risk, tagged with WHY -- two structurally different
    triggers get lumped into one list here, and a downstream LLM reading only
    the list (not this logic) can't tell them apart without an explicit tag:
    - 'behind_baseline': real variance/float/baseline evidence of slippage.
    - 'overdue_zero_float_no_baseline': critical, zero-or-negative float, and
      past its deadline, but with NO baseline/variance data recorded -- there
      is no slippage figure to report, only the fact that it's already late.
    behind_baseline takes priority when a task happens to satisfy both, since
    it's evidenced by an actual number rather than the absence of one.
    """
    open_mask = ~tasks["status"].isin(CLOSED_STATUSES)
    negative_float = tasks["total_float"].fillna(0) < 0
    negative_variance = tasks["variance_days"].fillna(0) < 0
    slipped_baseline = tasks["baseline_finish"].notna() & (tasks["baseline_finish"] < report_ts)
    behind_baseline = negative_float | negative_variance | slipped_baseline

    # A critical task that's already overdue with zero-or-negative float is at
    # risk by definition, even with no variance/baseline data recorded --
    # don't let missing baseline data hide a risk that's independently
    # evidenced by the calendar. This catches critical tasks whose baseline
    # was simply never filled in (see _missing_baseline_data_gaps).
    is_overdue = tasks["end_date"].notna() & (tasks["end_date"] < report_ts) & open_mask
    zero_or_negative_float = tasks["total_float"].fillna(0) <= 0
    overdue_zero_float = is_overdue & zero_or_negative_float

    at_risk_mask = tasks["is_critical"] & open_mask & (behind_baseline | overdue_zero_float)
    result = tasks[at_risk_mask].copy()
    result["risk_reason"] = "overdue_zero_float_no_baseline"
    result.loc[behind_baseline.loc[result.index], "risk_reason"] = "behind_baseline"
    return result


def _missing_baseline_data_gaps(tasks: pd.DataFrame) -> list:
    """Critical, zero-or-lower-float tasks with neither variance_days nor
    baseline_finish recorded -- critical_at_risk can't weigh their slippage
    without this data, so flag it explicitly rather than silently undercounting."""
    zero_or_negative_float = tasks["total_float"].fillna(0) <= 0
    missing_variance = tasks["variance_days"].isna()
    missing_baseline = tasks["baseline_finish"].isna()
    mask = tasks["is_critical"] & zero_or_negative_float & missing_variance & missing_baseline
    return [
        f"critical task '{row['task_name']}' has no baseline/variance data recorded "
        f"-- risk may be undercounted."
        for _, row in tasks[mask].iterrows()
    ]


def _schedule_variance_stats(tasks: pd.DataFrame) -> dict:
    variance = tasks["variance_days"].dropna()
    if variance.empty:
        return {"count": 0, "mean_days": None, "median_days": None, "min_days": None,
                "max_days": None, "worst_tasks": []}
    worst = tasks.loc[variance.sort_values().index[:5]]
    return {
        "count": int(variance.count()),
        "mean_days": round(float(variance.mean()), 1),
        "median_days": round(float(variance.median()), 1),
        "min_days": float(variance.min()),
        "max_days": float(variance.max()),
        "worst_tasks": [_task_ref(row) for _, row in worst.iterrows()],
    }


def _pct_complete_vs_timeline(tasks: pd.DataFrame, report_ts: pd.Timestamp) -> dict:
    pct_complete_avg = tasks["pct_complete"].dropna()
    project_start = tasks["start_date"].dropna().min() if tasks["start_date"].notna().any() else pd.NaT
    project_end = tasks["end_date"].dropna().max() if tasks["end_date"].notna().any() else pd.NaT

    pct_timeline_elapsed = None
    if pd.notna(project_start) and pd.notna(project_end) and project_end > project_start:
        total_span = (project_end - project_start).days
        elapsed = (report_ts - project_start).days
        pct_timeline_elapsed = round(max(0.0, min(1.0, elapsed / total_span)), 3)

    return {
        "pct_complete_avg": round(float(pct_complete_avg.mean()), 3) if len(pct_complete_avg) else None,
        "pct_timeline_elapsed": pct_timeline_elapsed,
        "project_start": _fmt_date(project_start),
        "project_end": _fmt_date(project_end),
    }


def _milestones(tasks: pd.DataFrame, report_ts: pd.Timestamp) -> tuple:
    """Phase/milestone roll-up: only meaningful where phase_milestone tagging
    exists (S2P layout). Returns (milestones_list, extra_data_gaps)."""
    tagged = tasks[tasks["phase_milestone"].notna()]
    if tagged.empty:
        return [], ["no Phase/Milestone tagging present in this plan -- milestone "
                     "completion-vs-plan cannot be computed for it"]

    milestones = []
    for name, group in tagged.groupby("phase_milestone"):
        pct = group["pct_complete"].dropna()
        latest_baseline_finish = group["baseline_finish"].dropna().max() if group["baseline_finish"].notna().any() else pd.NaT
        all_completed = (group["status"] == "Completed").all()
        if all_completed:
            phase_status = "Completed"
        elif pd.notna(latest_baseline_finish) and latest_baseline_finish < report_ts:
            phase_status = "Behind schedule"
        else:
            phase_status = "On track"
        milestones.append({
            "phase_milestone": name,
            "task_count": int(len(group)),
            "pct_complete_avg": round(float(pct.mean()), 3) if len(pct) else None,
            "latest_baseline_finish": _fmt_date(latest_baseline_finish),
            "phase_status": phase_status,
        })
    return milestones, []


def _blockers(tasks: pd.DataFrame) -> tuple:
    blockers = []
    on_hold = tasks[tasks["on_hold"]]
    not_applicable = tasks[tasks["not_applicable"]]
    commented = tasks[tasks["status_comment"].notna()]

    for _, row in on_hold.iterrows():
        blockers.append({**_task_ref(row), "blocker_type": "on_hold", "comment": row.get("status_comment")})
    for _, row in commented.iterrows():
        comment = (row.get("status_comment") or "").lower()
        if any(k in comment for k in BLOCKER_KEYWORDS):
            blockers.append({**_task_ref(row), "blocker_type": "flagged_comment", "comment": row.get("status_comment")})

    return blockers, len(not_applicable)


def compute_metrics(df: pd.DataFrame, report_date=None) -> dict:
    """Compute all deterministic metrics for one normalized project plan.

    `df` is the normalized frame from parser.load_project_plan(). Rows with
    is_duplicate_rollup=True are excluded from every aggregate below.
    """
    report_ts = _to_report_timestamp(report_date)

    total_rows = len(df)
    dup_mask = df["is_duplicate_rollup"]
    excluded_rows = df[dup_mask]
    tasks = df[~dup_mask].copy()

    data_gaps = _dedup_gap_warnings(df)

    status_counts = tasks["status"].value_counts(dropna=False).to_dict()

    overdue = _overdue_tasks(tasks, report_ts)
    critical_at_risk = _critical_at_risk_tasks(tasks, report_ts)
    variance_stats = _schedule_variance_stats(tasks)
    timeline = _pct_complete_vs_timeline(tasks, report_ts)
    milestones, milestone_gaps = _milestones(tasks, report_ts)
    blockers, not_applicable_count = _blockers(tasks)
    data_gaps.extend(milestone_gaps)
    data_gaps.extend(_missing_baseline_data_gaps(tasks))

    task_count = len(tasks)
    return {
        "project_name": tasks["project_name"].iloc[0] if task_count else None,
        "report_date": report_ts.strftime("%Y-%m-%d"),
        "total_rows_in_file": total_rows,
        "duplicate_rollup_excluded_count": int(dup_mask.sum()),
        "duplicate_rollup_rows": [_task_ref(row) for _, row in excluded_rows.iterrows()],
        "task_count": task_count,
        "status_counts": status_counts,
        "pct_complete_avg": timeline["pct_complete_avg"],
        "pct_timeline_elapsed": timeline["pct_timeline_elapsed"],
        "project_start": timeline["project_start"],
        "project_end": timeline["project_end"],
        "overdue": {
            "count": int(len(overdue)),
            "pct": round(len(overdue) / task_count, 3) if task_count else None,
            "tasks": [_task_ref(row) for _, row in overdue.iterrows()],
        },
        "critical_at_risk": {
            "count": int(len(critical_at_risk)),
            "tasks": [
                {**_task_ref(row), "risk_reason": row["risk_reason"]}
                for _, row in critical_at_risk.iterrows()
            ],
        },
        "schedule_variance": variance_stats,
        "milestones": milestones,
        "blockers": blockers,
        "not_applicable_count": not_applicable_count,
        "on_hold_count": int(tasks["on_hold"].sum()),
        "data_quality_gaps": data_gaps,
    }


if __name__ == "__main__":
    import os

    from parser import load_project_plan

    REPORT_DATE = "2026-07-10"
    data_dir = os.path.join(os.path.dirname(__file__), "data")

    for fname in sorted(os.listdir(data_dir)):
        if not fname.lower().endswith(".xlsx") or fname.startswith("~$"):
            continue
        path = os.path.join(data_dir, fname)
        df, parse_warnings = load_project_plan(path)
        m = compute_metrics(df, report_date=REPORT_DATE)

        print("=" * 100)
        print(f"{fname} -- {m['project_name']}  (as of {m['report_date']})")
        print(f"total rows in file: {m['total_rows_in_file']}")
        print(f"  excluded as duplicate-rollup echoes: {m['duplicate_rollup_excluded_count']}")
        print(f"  tasks counted in aggregates: {m['task_count']}")
        print(f"status counts: {m['status_counts']}")
        print(f"% complete (avg): {m['pct_complete_avg']}   % timeline elapsed: {m['pct_timeline_elapsed']}")
        print(f"project window: {m['project_start']} .. {m['project_end']}")
        print(f"overdue tasks: {m['overdue']['count']} ({m['overdue']['pct']})")
        for t in m["overdue"]["tasks"][:5]:
            print(f"    - {t['task_name']!r} due {t['end_date']} status={t['status']}")
        print(f"critical-path tasks at risk: {m['critical_at_risk']['count']}")
        for t in m["critical_at_risk"]["tasks"][:5]:
            print(f"    - {t['task_name']!r} float={t['total_float']} variance={t['variance_days']} "
                  f"baseline_finish={t['baseline_finish']}")
        sv = m["schedule_variance"]
        print(f"schedule variance: n={sv['count']} mean={sv['mean_days']}d median={sv['median_days']}d "
              f"min={sv['min_days']}d max={sv['max_days']}d")
        print(f"milestones ({len(m['milestones'])}):")
        for ms in m["milestones"]:
            print(f"    - {ms['phase_milestone']}: {ms['task_count']} tasks, "
                  f"pct_complete_avg={ms['pct_complete_avg']}, status={ms['phase_status']}")
        print(f"blockers: {len(m['blockers'])}   on_hold: {m['on_hold_count']}   "
              f"not_applicable: {m['not_applicable_count']}")
        for b in m["blockers"]:
            print(f"    - {b['task_name']!r}: {b['comment']!r} ({b['blocker_type']})")
        print(f"data-quality gaps ({len(m['data_quality_gaps'])}):")
        for g in m["data_quality_gaps"]:
            print(f"    - {g}")
        print()
