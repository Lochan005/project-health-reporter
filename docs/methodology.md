# RAG Health Methodology — Project Health Reporting Agent

## Purpose
This document defines how the agent assigns a Red / Amber / Green (RAG) health
status to a project, and the assumptions it makes about the source data. The
design principle throughout is **deterministic math, LLM judgment**: all
numeric signals are computed in plain Python from the project plan; the
language model interprets those signals, weighs conflicting ones, and produces
the plain-English reasoning — it never does the arithmetic.

## Signals used
The agent computes the following from each project plan, per reporting date:

1. **Schedule slippage (baseline variance).** For every task, current end date
   vs. its baseline finish, in days. Aggregated to project-level mean/median
   and worst offenders.
2. **Overdue tasks.** Tasks whose current end date has already passed the
   reporting date and are not in a closed status. *Closed* = Completed or Not
   Applicable; on-hold tasks whose deadline has passed still count as overdue.
3. **Critical-at-risk tasks.** Tasks on the critical path (flagged critical,
   with zero/low float) that are either **tracking behind baseline** (negative
   variance / slipped baseline) **OR already overdue** — even when no baseline
   is recorded to measure slippage against. This surfaces risk on critical work
   whether the evidence is baseline slippage or a missed deadline, and is
   deliberately distinct from the plain overdue count: it isolates risk on the
   *critical path* specifically, which is where a slip threatens the committed
   end date. Where a critical zero-float task has no baseline data at all, that
   absence is itself logged as a data-quality gap so the risk isn't silently
   undercounted.
4. **Milestone health.** Completion of milestone/phase-tagged tasks vs. plan
   (available only where the source file tags milestones).
5. **Blockers.** Extracted from task status/comment text: explicit on-hold
   status, pending sign-offs ("Yet to receive Sign off"), and unresolved
   dependencies ("TBD, depends on…").
6. **Progress vs. elapsed time.** Project % complete compared against the % of
   the planned timeline that has elapsed as of the reporting date.
7. **Stakeholder sentiment.** Tone and urgency inferred from status-comment
   free text (e.g. presence or absence of escalation language).

## How signals map to RAG status
Thresholds are defined in one place (`config.py`) so they are auditable and
tunable. The status is not a mechanical formula — the orchestrator weighs the
signals and resolves conflicts — but it is anchored to these rules:

- **RED** — any of: a critical-path task overdue; project baseline variance
  worse than ~10% of remaining duration; a hard blocker with no owner or date;
  or a key sign-off overdue beyond its grace period. In short: the project is
  behind in a way that threatens the committed end date and requires
  intervention.
- **AMBER** — baseline variance in the ~3–10% range; milestones slipping but
  recoverable; sign-offs pending but within a grace window; or material data
  gaps that prevent a confident GREEN. The project is not yet failing but is
  trending the wrong way or is not fully visible.
- **GREEN** — on or ahead of baseline, no critical-path tasks overdue, and no
  open blockers.

## Conflict resolution (the core of the judgment step)
Real projects send mixed signals, and the orchestrator is explicitly designed
to reconcile them rather than average them into a single number. The canonical
case in the sample data: a project can be **ahead on raw % complete yet carry
multiple zero-float critical-path tasks tracking weeks behind baseline, plus
unresolved sign-off blockers.** A naive schedule-only read would call that
Green; the methodology pulls it toward Amber or Red because the critical-path
risk and blockers threaten the committed date regardless of aggregate percent
complete. The final report states, in plain English, which signals drove the
verdict and how any conflict was resolved.

## Cross-check against the plan's own labels
Several source files carry a Schedule Health or per-task RAG column set by the
project manager. The agent computes its verdict **independently** and then
compares it against these PM-reported labels, noting agreement or discrepancy.
This turns the PM's own assessment into a signal to reconcile rather than a
value to copy, and highlights cases where reported health and computed health
diverge.

## Handling incomplete or messy data
The agent is built to degrade gracefully rather than fail or silently mislead:
- Excel serial dates, malformed cells (`#REF`, unparseable values), variance
  stored as strings (`-8d`), and blank fields are all normalized in parsing;
  anything unrecoverable is logged as a data-quality gap, not dropped silently.
- Duplicate rollup rows (a phase summary that repeats its own name as its sole
  child) are detected by shared parent context — not merely a matching name —
  and excluded from aggregate counts so they don't double-count, while
  remaining inspectable.
- If a model call fails, that worker's contribution is recorded as a data gap
  and the report still generates; the run never crashes on a single failure.
- Data gaps are surfaced in the report and can themselves push a verdict from
  Green to Amber, since low visibility is itself a risk.

## Assumptions
- **No budget data exists in the provided plans.** Budget burn is therefore not
  a current input. Were it available (planned vs. actual spend, burn rate vs.
  % complete), it would slot in as an additional RED/AMBER trigger — e.g. spend
  materially outpacing progress — using the same threshold-based approach.
- Dates are Excel serial numbers (origin 1899-12-30) unless already parsed.
- Task hierarchy is inferred from the outline/ancestor structure in each file.
- Where a file lacks a signal (e.g. no milestone tagging), that signal is
  reported as unavailable rather than assumed healthy.
- "Weekly" reporting is simulated by running the same plan as of different
  report dates, since only one snapshot of each plan is provided; overdue and
  elapsed-time calculations shift with the chosen date.
