# Zycus Project Health Reporting Agent

A multi-agent (orchestrator–worker) system that reads messy, real-world
project plan Excel files, computes objective schedule/risk metrics in plain
Python, and uses the OpenAI API only for judgment: assigning a Red/Amber/Green
(RAG) health status with plain-English reasoning, then producing weekly
Markdown reports per project and a 5–7 slide executive PowerPoint deck
synthesized across the whole portfolio.

Design principle throughout: **deterministic math, LLM judgment.** All
counting, date arithmetic, and variance calculations happen in pure Python
(`metrics.py`); the LLM never does arithmetic — it interprets already-computed
signals, resolves conflicts between them, and writes the narrative.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env          # then edit .env and set OPENAI_API_KEY=sk-...
```

Place the two source workbooks in `data/` (already present in this repo):
`Project Plan B.xlsx` and `S2P Project.xlsx`.

## Running the pipeline

**Phase A — parse only** (sanity check, no API calls):

```bash
python parser.py
```

Prints a normalized summary for both files and any data-quality warnings
found (bad dates, `#REF`/unparseable cells, duplicate rollup rows, etc.).

**Phase B — weekly per-project reports:**

```bash
# Free dry run against tests/fixtures/, zero API calls:
python run_weekly.py --mock

# Real run, analyzing each plan "as of" a given date:
python run_weekly.py --report-date 2026-06-19
python run_weekly.py --report-date 2026-06-26
python run_weekly.py --report-date 2026-07-03
python run_weekly.py --report-date 2026-07-10
```

Each run writes, per project per date, both a human-readable report and its
raw orchestrator JSON to `outputs/weekly/`:

```
outputs/weekly/{project}_{report_date}.md
outputs/weekly/{project}_{report_date}.json
```

Flags:
- `--report-date YYYY-MM-DD` — analyze the plan as of this date (default: today). Since only one snapshot of each plan exists, "weekly" reporting is simulated by re-running the same file at different dates — overdue counts and % timeline elapsed shift accordingly.
- `--mock` — use canned fixtures from `tests/fixtures/` instead of calling the OpenAI API.
- `--no-cache` — bypass the disk cache in `cache/` and force fresh API calls.

**Phase C — executive deck:**

```bash
python synthesize.py
```

Reads every JSON in `outputs/weekly/`, runs two cross-project specialist
workers (trend + recommendations), and writes
`outputs/monthly/portfolio_health_deck.pptx`. Same `--mock` / `--no-cache`
flags apply.

**Tests:**

```bash
pytest tests/
```

Covers Excel serial-date conversion and variance/duration string parsing
(`tests/test_parsing.py`).

## Architecture

```
parser.py        normalizes both Excel layouts into one common schema
metrics.py        pure-Python metrics: variance, overdue, critical-at-risk,
                  milestones, blockers, % complete vs. elapsed, data gaps
workers.py        3 specialist LLM calls: ScheduleAnalyst, RiskBlockerAnalyst,
                  SentimentAnalyst — small curated context, strict JSON schema
orchestrator.py   runs the 3 workers concurrently, then ONE merge call that
                  resolves conflicts and produces the final RAG verdict
report.py         renders the verdict to outputs/weekly/*.md and *.json
synthesize.py     Phase 3: reads all weekly JSONs, runs 2 cross-project
                  workers (TrendAnalyst, RecommendationsAnalyst), ONE synthesis
                  call for slide content, then builds the .pptx with python-pptx
run_weekly.py     entry point: parser -> metrics -> orchestrator -> report,
                  for every file in data/
llm_client.py     the only path to the OpenAI API: disk cache, --mock,
                  retry-once, usage/cost logging
config.py         MODELS, RAG_THRESHOLDS, MAX_TOKENS — the only place these
                  are configured
```

### Why orchestrator–worker

- **Workers get small, focused contexts.** Each of ScheduleAnalyst,
  RiskBlockerAnalyst, and SentimentAnalyst receives only a curated excerpt
  relevant to its question (overdue/critical-path tasks, blocker comments,
  free-text sentiment) — never the full task table. Smaller context is both
  cheaper and gives more reliable reasoning than one call trying to do
  everything at once.
- **Workers run in parallel** via `ThreadPoolExecutor`, since they're
  independent questions over the same data — no reason to pay their latency
  serially.
- **The orchestrator makes exactly one more call — the merge** — that
  receives all three worker outputs plus the RAG methodology rules and is
  responsible for conflict resolution (e.g. schedule metrics look fine but
  blockers are severe → AMBER, not GREEN), and for comparing its verdict
  against the plan's own Schedule Health / RAG columns.
- **The final `blockers` list is deterministic, not model-generated.** An
  earlier version let the merge call regenerate the blocker list from
  scratch; across real runs this consistently dropped the highest-severity
  blockers and once fabricated a detail not present in the input. The merge
  call now only explains a fixed, already-ranked blocker list built directly
  from `RiskBlockerAnalyst`'s output — it never rewrites it.
- **Nothing crashes on a single LLM failure.** `llm_client.py` retries once,
  then raises; callers catch that, log a `data_gaps` entry naming the failed
  worker, and the report/deck still generates — degraded, never absent.

Same pattern one level up in `synthesize.py`: two cross-project workers
(TrendAnalyst, RecommendationsAnalyst) run in parallel over data from *all*
weekly JSONs, then one synthesis call turns their output plus a deterministic
portfolio summary into slide content — explicitly instructed to produce
cross-project comparisons, not per-project summaries stapled together.

### RAG methodology

Full write-up in [`docs/methodology.md`](docs/methodology.md). Summary:

- **RED** — a critical-path task is overdue, or schedule variance is worse
  than -10% of remaining duration, or a hard blocker has no owner/date, or a
  key sign-off is overdue beyond its grace period.
- **AMBER** — variance between -3% and -10%, milestones slipping but
  recoverable, sign-offs pending within grace, or data gaps preventing a
  confident GREEN.
- **GREEN** — on/ahead of baseline, no critical-path overdue tasks, no open
  blockers.

Thresholds live in `config.py` (`RAG_THRESHOLDS`) so they're auditable and
tunable in one place. The orchestrator always compares its computed verdict
against the file's own Schedule Health / per-task RAG columns and states
agreement or disagreement in its reasoning.

**Assumption:** none of the provided plans contain budget/cost data, so the
verdict is schedule- and risk-based only. If budget data were available
(planned vs. actual spend, burn rate vs. % complete), it would slot in as an
additional RED/AMBER trigger using the same threshold approach.

### Handling messy data

`parser.py` normalizes both source layouts into one schema and never crashes
on bad input:
- Excel serial dates (origin 1899-12-30) and plain date strings both parse
  to the same type.
- `#REF`, `#UNPARSEABLE`, and blank cells are logged as data-quality warnings
  and treated as missing, not fatal.
- Variance stored as strings (`-8d`, `6d`) or numeric 0 both normalize to a
  signed day count.
- Duplicate rollup rows (a phase row repeating its own name as its sole
  child) are detected via shared parent context and excluded from aggregate
  counts, while remaining inspectable.

### Cost discipline

Total API budget target: ~$5.

- Every call goes through `gpt-4o-mini` (`config.py MODELS`) — the only place
  model names are set.
- `llm_client.py` disk-caches every response in `cache/`, keyed on
  `sha256(model + messages + schema)`; a cache hit skips the API entirely.
  `--no-cache` forces fresh calls.
- `--mock` returns fixtures from `tests/fixtures/` with zero API calls —
  useful for iterating on report rendering or the deck builder for free.
- One retry on any API/JSON failure; on repeated failure the run degrades
  gracefully (a `data_gaps` note, or a deterministic fallback verdict/deck) —
  it never crashes.
- `max_tokens` caps: workers 600, merge 1000, synthesis 1500 (`config.py MAX_TOKENS`).
- Exactly 3 worker calls + 1 merge call per project per week, and 2 worker
  calls + 1 synthesis call for the whole monthly deck — never an LLM call
  inside a per-task loop.
- `print_usage_summary()` (called at the end of every run) reports API call
  count, cache hits, mock calls, token totals, and estimated cost.

## Bonus: scheduled weekly run

[`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) runs
`python run_weekly.py` every Monday at 06:00 UTC (and on manual
`workflow_dispatch`), reading `OPENAI_API_KEY` from repository secrets.

## Repo layout

```
zycus-health-agent/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .env.example
├── config.py
├── parser.py / metrics.py / workers.py / orchestrator.py
├── report.py / synthesize.py / run_weekly.py / llm_client.py
├── data/                  the two provided .xlsx plans
├── docs/methodology.md    one-page RAG methodology
├── outputs/weekly/        per-project, per-week .md + .json reports
├── outputs/monthly/       the executive .pptx deck
├── cache/                 LLM response cache (gitignored)
├── tests/                 test_parsing.py + fixtures/ for --mock
└── .github/workflows/weekly.yml
```
