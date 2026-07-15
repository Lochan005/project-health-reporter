# How to Run — Zycus Project Health Reporting Agent

## 1. Set up the environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## 2. Configure your API key

```bash
cp .env.example .env
```

Edit `.env` and set:

```
OPENAI_API_KEY=sk-...
```

`.env` is gitignored — never commit it.

## 3. Confirm input data is in place

`data/` should contain both source workbooks:

- `Project Plan B.xlsx`
- `S2P Project.xlsx`

## 4. Phase A — parse only (no API calls)

```bash
python parser.py
```

Prints a normalized summary for both files and lists any data-quality
warnings (bad dates, `#REF`/unparseable cells, duplicate rollup rows).
Should complete with zero exceptions.

## 5. Phase B — weekly per-project reports

Free dry run first, to confirm the pipeline works end to end with zero API
calls:

```bash
python run_weekly.py --mock
```

Then real runs, one per simulated report date:

```bash
python run_weekly.py --report-date 2026-06-19
python run_weekly.py --report-date 2026-06-26
python run_weekly.py --report-date 2026-07-03
python run_weekly.py --report-date 2026-07-10
```

Each run writes, per project per date, into `outputs/weekly/`:

```
{project}_{report_date}.md    human-readable report
{project}_{report_date}.json  raw orchestrator JSON (input to Phase C)
```

Useful flags:

| Flag | Effect |
|---|---|
| `--report-date YYYY-MM-DD` | Analyze the plan as of this date (default: today) |
| `--mock` | Use `tests/fixtures/` instead of calling the OpenAI API — zero cost |
| `--no-cache` | Bypass `cache/` and force fresh API calls |

## 6. Phase C — executive deck

```bash
python synthesize.py
```

Reads every JSON in `outputs/weekly/`, runs the cross-project trend and
recommendations workers, and writes:

```
outputs/monthly/portfolio_health_deck.pptx
```

Same `--mock` / `--no-cache` flags apply.

## 7. Run the tests

```bash
pytest tests/
```

Covers Excel serial-date conversion and variance/duration string parsing.

## Typical end-to-end sequence

```bash
python parser.py
python run_weekly.py --mock
python run_weekly.py --report-date 2026-06-19
python run_weekly.py --report-date 2026-06-26
python run_weekly.py --report-date 2026-07-03
python run_weekly.py --report-date 2026-07-10
python synthesize.py
pytest tests/
```

Each `run_weekly.py` / `synthesize.py` invocation prints a usage summary
(API calls, cache hits, mock calls, tokens, estimated cost) at the end.

## Notes

- Every LLM call goes through `llm_client.py`, which disk-caches responses
  in `cache/` — re-running the same `--report-date` a second time costs
  nothing (cache hit) unless you pass `--no-cache`.
- Nothing in the pipeline should ever raise/crash on bad data or a failed
  API call — failures degrade into a `data_gaps` note or a deterministic
  fallback instead.
- For full design rationale (why orchestrator-worker, RAG methodology,
  cost discipline), see [README.md](README.md) and
  [docs/methodology.md](docs/methodology.md).
