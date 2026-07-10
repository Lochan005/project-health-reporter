"""Entry point: parse -> metrics -> orchestrator -> report, for every file in data/."""

import argparse
import os
from datetime import date

from llm_client import print_usage_summary
from metrics import compute_metrics
from orchestrator import run_orchestrator
from parser import load_project_plan
from report import write_report

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-date", default=date.today().isoformat(),
                         help="Analyze the plan as of this date (YYYY-MM-DD). Default: today.")
    parser.add_argument("--mock", action="store_true",
                         help="Use tests/fixtures/ instead of calling the OpenAI API.")
    parser.add_argument("--no-cache", action="store_true",
                         help="Bypass the disk cache and force fresh API calls.")
    args = parser.parse_args()
    use_cache = not args.no_cache

    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.lower().endswith(".xlsx") or fname.startswith("~$"):
            continue
        path = os.path.join(DATA_DIR, fname)
        df, parse_warnings = load_project_plan(path)
        m = compute_metrics(df, report_date=args.report_date)
        result = run_orchestrator(df, m, mock=args.mock, use_cache=use_cache, parse_warnings=parse_warnings)
        md_path, json_path = write_report(m, result, source_file=fname)
        print(f"{fname}: RAG={result['rag_status']} confidence={result['confidence']} -> {md_path}")

    print_usage_summary()


if __name__ == "__main__":
    main()
