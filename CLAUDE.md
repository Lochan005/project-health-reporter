# Project Health Reporting Agent — Zycus AI Engineer Intern Assignment

## Goal
Build a multi-agent system (orchestrator–worker pattern, OpenAI API) that reads
project plan Excel files, determines RAG (Red/Amber/Green) health with
plain-English reasoning, produces weekly Markdown reports, and synthesizes a
5–7 slide executive PowerPoint across all projects.

Deadline: 11 July 2026 EOD.

## Repo structure (create and maintain exactly this)
```
zycus-health-agent/
├── CLAUDE.md
├── README.md                  # how to run + design decisions
├── requirements.txt
├── .env.example               # OPENAI_API_KEY=sk-...  (real .env is gitignored)
├── .gitignore                 # cache/, .env, __pycache__/, .venv/, *.pyc
├── config.py                  # MODELS dict, RAG thresholds, max_tokens caps
├── parser.py
├── metrics.py
├── workers.py
├── orchestrator.py
├── report.py
├── synthesize.py
├── run_weekly.py
├── llm_client.py              # OpenAI wrapper: caching, mock mode, retries, usage log
├── data/                      # the two provided xlsx files
├── docs/methodology.md        # one-page RAG methodology (deliverable)
├── outputs/
│   ├── weekly/                # per project per week: report .md + raw .json
│   └── monthly/               # executive deck .pptx
├── cache/                     # LLM response cache (gitignored)
├── tests/
│   ├── fixtures/              # canned worker/orchestrator JSONs for --mock
│   └── test_parsing.py        # date conversion + variance parsing tests
└── .github/workflows/weekly.yml   # cron bonus
```

## Input data (in `data/`)
Two real-world-messy project plans with DIFFERENT column layouts:

1. `Project_Plan_B.xlsx` — sheet "Project Plan". UniSan S2P implementation.
   Key columns: Ancestors (hierarchy level), Schedule Health, Task Name, Status,
   % Complete, Start/End Date, Duration, Predecessors, Total Float, Critical?,
   Baseline Start/Finish, Variance, Status Comment, Assigned To.
2. `S2P_Project.xlsx` — sheet "Outokumpu- S2P Project". Titan S2P implementation.
   Similar columns but different order, plus: Level, Phase/Milestone, On Hold?,
   Not Applicable?, an explicit per-task RAG column, and Comments containing
   blocker text like "Yet to receive Sign off" and "TBD, depends on 66,67,68".

Known data hazards (handle ALL gracefully — the assignment explicitly tests this):
- Dates are Excel serial numbers (e.g., 46064). Convert via origin 1899-12-30.
- `#REF` strings in Predecessors; `#UNPARSEABLE` cells; blanks throughout.
- Duplicate rollup rows at different hierarchy levels.
- Variance stored as strings like "-8d", "6d", or numeric 0.
- Normalize both layouts into ONE common schema in `parser.py`.
- Never crash on a missing column: record a data-quality warning and continue.

## Architecture: deterministic math, LLM judgment (orchestrator–worker)

### Deterministic layer (pure Python, NO LLM)
1. `parser.py` — load + normalize both layouts into a common pandas schema.
2. `metrics.py` — schedule variance stats, overdue task count/%, critical-path
   tasks at risk (Critical? + negative float or slipped baseline), milestone
   completion vs. plan, blocker/comment extraction, % complete vs. % timeline
   elapsed, data-quality gap list. Accepts a `report_date` parameter so the
   same plan can be analyzed "as of" different dates (simulated weekly runs).

### Agent layer (OpenAI API, all calls through llm_client.py)
3. `workers.py` — three specialist workers, each ONE focused API call with a
   small curated context and a strict JSON schema output (Structured Outputs,
   `strict: true`; every field in `required`, `additionalProperties: false`).
   - ScheduleAnalyst: metrics + slipped/overdue/critical task excerpt →
     {schedule_verdict, evidence[], slippage_summary}
   - RiskBlockerAnalyst: comments, on-hold, not-applicable, pending sign-off
     tasks → {blockers[], emerging_risks[], severity}
   - SentimentAnalyst: status/comment free text → {sentiment, signals[]}
4. `orchestrator.py` — dispatches the three workers (concurrently via
   ThreadPoolExecutor), then makes ONE merge call that receives all worker
   JSONs + the RAG methodology rules and returns:
   {
     "rag_status": "RED|AMBER|GREEN",
     "confidence": "high|medium|low",
     "reasoning": "plain English; must cite specific tasks and numbers and
                   explain how conflicting worker signals were resolved",
     "top_risks": [...], "blockers": [...], "data_gaps": [...],
     "recommended_actions": [...],
     "comparison_to_pm_reported_health": "agrees/disagrees + why"
   }
   Design rationale to preserve in README: workers get small focused contexts
   (better reasoning, cheaper), run in parallel, and the orchestrator performs
   conflict resolution (e.g., schedule Green but blockers severe → Amber).
5. `report.py` — render orchestrator output → `outputs/weekly/` as BOTH:
   - `{project}_{report_date}.md` (human report)
   - `{project}_{report_date}.json` (raw orchestrator JSON — Phase 3 input)
6. `synthesize.py` — Phase 3 monthly orchestrator: reads ALL weekly JSONs from
   outputs/weekly/, dispatches TrendAnalyst and RecommendationsAnalyst workers
   across projects (trends/risks ACROSS projects, not per-project summaries),
   merge call produces slide-by-slide content, then python-pptx builds a
   5–7 slide deck in `outputs/monthly/`.
7. `run_weekly.py` — entry point: for every file in `data/`, parse → metrics →
   orchestrator → report. Flags: `--report-date YYYY-MM-DD`, `--mock`,
   `--no-cache`. `.github/workflows/weekly.yml` runs it on a weekly cron
   (bonus deliverable; reads OPENAI_API_KEY from repo secrets).

## RAG methodology (thresholds in config.py; documented in docs/methodology.md)
- RED: critical-path task overdue, OR variance worse than -10% of remaining
  duration, OR hard blocker with no owner/date, OR key sign-off overdue >5 days.
- AMBER: variance -3% to -10%, milestones slipping but recoverable, pending
  sign-offs within grace period, or data gaps preventing a confident GREEN.
- GREEN: on/ahead of baseline, no critical overdue tasks, no open blockers.
- Documented assumption: no budget data in these files — state this and
  describe how budget burn would factor in if provided.
- Orchestrator must compare its verdict with the file's own Schedule Health /
  RAG columns and note agreement or discrepancy.

## Cost discipline (HARD REQUIREMENT — total API budget is ~$5)
- Default model for ALL calls: gpt-4o-mini. Model names live only in
  config.py (`MODELS = {"worker": "gpt-4o-mini", "merge": "gpt-4o-mini",
  "synthesis": "gpt-4o-mini"}`).
- llm_client.py wraps every OpenAI call with:
  - Disk cache: key = sha256(model + messages + schema), value = response JSON
    in `cache/`. On hit, skip the API. `--no-cache` forces fresh calls.
  - Mock mode: `--mock` returns fixtures from tests/fixtures/ — zero API calls.
  - Retry once on API/JSON failure; on repeated failure degrade gracefully
    (report proceeds with data_gaps noting the failed worker; never crash).
  - Usage logging: accumulate response.usage tokens, print estimated cost
    at end of every run.
- max_tokens caps: workers 600, orchestrator merge 1000, monthly synthesis 1500.
- Worker contexts: curated noteworthy-task excerpts only (overdue, red,
  blocked, commented, critical) — never the full task table.
- NEVER put an LLM call inside a per-task loop; calls are per-project-per-week
  only (3 workers + 1 merge), plus one monthly synthesis pass.

## Conventions
- Python 3.11+. Deps: pandas, openpyxl, openai, python-pptx, python-dotenv.
  Pin them in requirements.txt.
- API key: load .env via python-dotenv; read os.environ["OPENAI_API_KEY"].
  Never hardcode. .env is gitignored; commit .env.example instead.
- Type hints, small functions, no agent framework (no LangChain) — the
  orchestration logic must be visible plain Python.
- Every module runnable standalone; tests for date conversion and variance
  parsing in tests/test_parsing.py.
- Commit after each working phase with a clear message.

## Definition of done per phase
- Phase A: `python parser.py` prints a clean normalized summary for BOTH files
  with zero exceptions, listing any data-quality warnings found.
- Phase B: `python run_weekly.py --mock` runs the full pipeline free; then
  real runs at 4 report dates (e.g., --report-date 2026-06-19, 06-26, 07-03,
  07-10) produce 4 weekly .md+.json outputs PER project, whose reasoning names
  actual tasks, cites actual numbers, and explains conflict resolution.
- Phase C: `python synthesize.py` produces a 5–7 slide .pptx a VP could
  present with minimal edits.

## Final deliverables checklist (maps to the assignment email)
- [ ] docs/methodology.md — one-page RAG methodology
- [ ] Working agent code + README run instructions
- [ ] outputs/weekly/ — 4 sample weekly reports per project (md + json)
- [ ] outputs/monthly/ — final 5–7 slide .pptx
- [ ] README design-decisions section (or 2-min Loom link)
- [ ] .github/workflows/weekly.yml (bonus scheduler)
