"""Renders orchestrator output to outputs/weekly/ as .md (human report) and
.json (raw orchestrator JSON + a compact metrics snapshot, so synthesize.py's
Phase 3 trend analysis doesn't need to re-parse Excel for each project/week).
"""

import json
import os
import re

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "weekly")


def _slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name or "project").strip("_")


def _bullet_list(items: list) -> str:
    if not items:
        return "- (none)"
    return "\n".join(f"- {item}" for item in items)


def _render_markdown(metrics: dict, result: dict, source_file: str) -> str:
    variance = metrics["schedule_variance"]
    lines = [
        f"# {metrics['project_name']} -- Weekly Health Report ({metrics['report_date']})",
        "",
        f"**RAG Status:** {result['rag_status']}&nbsp;&nbsp;**Confidence:** {result['confidence']}",
        f"**Source file:** {source_file}",
        "",
        "## Reasoning",
        result["reasoning"],
        "",
        "## Top Risks",
        _bullet_list(result["top_risks"]),
        "",
        "## Blockers",
        _bullet_list(result["blockers"]),
        "",
        "## Data Gaps",
        _bullet_list(result["data_gaps"]),
        "",
        "## Recommended Actions",
        _bullet_list(result["recommended_actions"]),
        "",
        "## Comparison to PM-Reported Health",
        result["comparison_to_pm_reported_health"],
        "",
        "## Deterministic Metrics Snapshot",
        f"- Tasks counted: {metrics['task_count']} "
        f"(excluded {metrics['duplicate_rollup_excluded_count']} duplicate-rollup rows "
        f"out of {metrics['total_rows_in_file']} total)",
        f"- Status breakdown: {metrics['status_counts']}",
        f"- % complete (avg): {metrics['pct_complete_avg']}  |  % timeline elapsed: {metrics['pct_timeline_elapsed']}",
        f"- Project window: {metrics['project_start']} .. {metrics['project_end']}",
        f"- Overdue tasks: {metrics['overdue']['count']} ({metrics['overdue']['pct']})",
        f"- Critical-path tasks at risk: {metrics['critical_at_risk']['count']}",
        f"- Schedule variance: n={variance['count']}, mean={variance['mean_days']}d, "
        f"median={variance['median_days']}d, min={variance['min_days']}d, max={variance['max_days']}d",
        f"- On-hold: {metrics['on_hold_count']}  |  Not applicable: {metrics['not_applicable_count']}",
    ]
    if metrics["milestones"]:
        lines.append("- Milestones:")
        for ms in metrics["milestones"]:
            lines.append(
                f"    - {ms['phase_milestone']}: {ms['task_count']} task(s), "
                f"pct_complete_avg={ms['pct_complete_avg']}, status={ms['phase_status']}"
            )
    return "\n".join(lines) + "\n"


def _metrics_snapshot(metrics: dict) -> dict:
    variance = {k: v for k, v in metrics["schedule_variance"].items() if k != "worst_tasks"}
    return {
        "task_count": metrics["task_count"],
        "duplicate_rollup_excluded_count": metrics["duplicate_rollup_excluded_count"],
        "status_counts": metrics["status_counts"],
        "pct_complete_avg": metrics["pct_complete_avg"],
        "pct_timeline_elapsed": metrics["pct_timeline_elapsed"],
        "overdue": metrics["overdue"]["count"],
        "overdue_pct": metrics["overdue"]["pct"],
        "critical_at_risk_count": metrics["critical_at_risk"]["count"],
        "schedule_variance": variance,
    }


def write_report(metrics: dict, orchestrator_output: dict, source_file: str) -> tuple:
    """Writes {project}_{report_date}.md and .json to outputs/weekly/.
    Returns (md_path, json_path)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    slug = _slugify(metrics["project_name"])
    base = f"{slug}_{metrics['report_date']}"
    md_path = os.path.join(OUTPUT_DIR, f"{base}.md")
    json_path = os.path.join(OUTPUT_DIR, f"{base}.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_render_markdown(metrics, orchestrator_output, source_file))

    json_payload = {
        "project_name": metrics["project_name"],
        "report_date": metrics["report_date"],
        "source_file": source_file,
        "metrics_snapshot": _metrics_snapshot(metrics),
        **orchestrator_output,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, default=str)

    return md_path, json_path


if __name__ == "__main__":
    import sys

    from parser import load_project_plan
    from metrics import compute_metrics
    from orchestrator import run_orchestrator

    path = sys.argv[1] if len(sys.argv) > 1 else "data/S2P Project.xlsx"
    df, parse_warnings = load_project_plan(path)
    m = compute_metrics(df, report_date="2026-07-10")
    result = run_orchestrator(df, m, mock=True, parse_warnings=parse_warnings)
    md_path, json_path = write_report(m, result, source_file=os.path.basename(path))
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")
