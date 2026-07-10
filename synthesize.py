"""Phase 3 monthly orchestrator: cross-project trends -> executive .pptx deck.

Reads every weekly report JSON from outputs/weekly/ (produced by run_weekly.py),
dispatches two specialist workers concurrently (TrendAnalyst,
RecommendationsAnalyst -- both look ACROSS projects/weeks, not at one project
in isolation), then makes ONE synthesis merge call that turns their output
plus a deterministic portfolio summary into slide-by-slide content. python-pptx
then builds a 5-7 slide deck from that content. Same cost-discipline pattern
as workers.py/orchestrator.py: small curated contexts, workers run in
parallel, exactly one combine call.
"""

import glob
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_client import LLMCallFailed, call_llm, print_usage_summary

WEEKLY_DIR = os.path.join(os.path.dirname(__file__), "outputs", "weekly")
MONTHLY_DIR = os.path.join(os.path.dirname(__file__), "outputs", "monthly")

SLIDE_TYPES_IN_ORDER = ["title", "trends", "risks", "status_deep_dive", "recommendations", "next_steps"]


# ---------------------------------------------------------------------------
# Deterministic layer -- no LLM. Loads weekly JSONs and curates cross-project
# excerpts, the same "small focused context" discipline as workers.py.
# ---------------------------------------------------------------------------

def load_weekly_reports(weekly_dir: str = None) -> list:
    weekly_dir = weekly_dir or WEEKLY_DIR
    reports = []
    for path in sorted(glob.glob(os.path.join(weekly_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            reports.append(json.load(f))
    return reports


def group_by_project(reports: list) -> dict:
    """project_name -> its reports, sorted oldest to newest by report_date."""
    grouped = {}
    for r in reports:
        grouped.setdefault(r["project_name"], []).append(r)
    for name in grouped:
        grouped[name].sort(key=lambda r: r["report_date"])
    return grouped


def build_portfolio_summary(grouped: dict) -> dict:
    """Latest snapshot per project plus portfolio-wide RAG counts."""
    projects = []
    rag_counts = {"RED": 0, "AMBER": 0, "GREEN": 0}
    for name, reports in grouped.items():
        latest = reports[-1]
        ms = latest["metrics_snapshot"]
        rag_counts[latest["rag_status"]] = rag_counts.get(latest["rag_status"], 0) + 1
        projects.append({
            "project_name": name,
            "latest_report_date": latest["report_date"],
            "rag_status": latest["rag_status"],
            "confidence": latest["confidence"],
            "task_count": ms["task_count"],
            "pct_complete_avg": ms["pct_complete_avg"],
            "pct_timeline_elapsed": ms["pct_timeline_elapsed"],
            "overdue": ms["overdue"],
            "overdue_pct": ms["overdue_pct"],
            "critical_at_risk_count": ms["critical_at_risk_count"],
            "weeks_tracked": len(reports),
        })
    return {"projects": projects, "rag_counts": rag_counts, "project_count": len(projects)}


def build_trend_excerpt(grouped: dict) -> list:
    """One compact row per project per tracked week -- lets TrendAnalyst see
    the trajectory across BOTH projects and BOTH the week axis and the
    project axis, without needing the full weekly JSONs."""
    rows = []
    for name, reports in grouped.items():
        for r in reports:
            ms = r["metrics_snapshot"]
            rows.append({
                "project_name": name,
                "report_date": r["report_date"],
                "rag_status": r["rag_status"],
                "overdue_pct": ms["overdue_pct"],
                "critical_at_risk_count": ms["critical_at_risk_count"],
                "pct_complete_avg": ms["pct_complete_avg"],
                "pct_timeline_elapsed": ms["pct_timeline_elapsed"],
                "schedule_variance_mean_days": ms["schedule_variance"]["mean_days"],
            })
    return rows


def _recurring_items(reports: list, field: str, min_weeks: int = 2) -> list:
    """Items (exact text match) appearing in `field` across >= min_weeks of
    this project's own weekly reports -- distinguishes a chronic, unresolved
    issue from a one-off mentioned in a single week."""
    counter = Counter()
    for r in reports:
        for item in set(r.get(field) or []):
            counter[item] += 1
    return [item for item, count in counter.items() if count >= min_weeks]


def build_recommendations_excerpt(grouped: dict) -> list:
    """Per project: latest risks/blockers/actions/gaps, plus which of them
    recurred across multiple weeks (computed deterministically here, not left
    for the LLM to spot by re-reading every week's raw text)."""
    out = []
    for name, reports in grouped.items():
        latest = reports[-1]
        out.append({
            "project_name": name,
            "latest_rag_status": latest["rag_status"],
            "latest_top_risks": latest["top_risks"],
            "latest_blockers": latest["blockers"],
            "latest_recommended_actions": latest["recommended_actions"],
            "latest_data_gaps": latest["data_gaps"],
            "recurring_top_risks_across_weeks": _recurring_items(reports, "top_risks"),
            "recurring_blockers_across_weeks": _recurring_items(reports, "blockers"),
        })
    return out


# ---------------------------------------------------------------------------
# Structured Output schemas (strict: true)
# ---------------------------------------------------------------------------

TREND_ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "trend_direction": {"type": "string", "enum": ["improving", "stable", "worsening", "mixed"]},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "trend_summary": {"type": "string"},
    },
    "required": ["trend_direction", "evidence", "trend_summary"],
    "additionalProperties": False,
}

RECOMMENDATIONS_ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "cross_project_risks": {"type": "array", "items": {"type": "string"}},
        "recommendations": {"type": "array", "items": {"type": "string"}},
        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["cross_project_risks", "recommendations", "priority"],
    "additionalProperties": False,
}

SYNTHESIS_SCHEMA = {
    "type": "object",
    "properties": {
        "slides": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slide_type": {"type": "string", "enum": SLIDE_TYPES_IN_ORDER},
                    "title": {"type": "string"},
                    "subtitle": {"type": ["string", "null"]},
                    "bullets": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["slide_type", "title", "subtitle", "bullets"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["slides"],
    "additionalProperties": False,
}

SYNTHESIS_SYSTEM_PROMPT = (
    "You are the monthly synthesis merge step, producing exec-ready slide content for a "
    "portfolio health deck spanning ALL tracked projects. You receive: (1) a deterministic "
    "portfolio summary (latest RAG status/confidence/key metrics per project), "
    "(2) TrendAnalyst's cross-project trend analysis, (3) RecommendationsAnalyst's "
    "cross-project risk/recommendation synthesis.\n\n"
    "Produce EXACTLY 6 slides, one of each slide_type, IN THIS ORDER: "
    "'title' (portfolio RAG summary -- how many projects RED/AMBER/GREEN, one-line overall "
    "read), 'trends' (cross-project trends from TrendAnalyst, citing specific project names "
    "and numbers), 'risks' (emerging risks from RecommendationsAnalyst, prioritized), "
    "'status_deep_dive' (group projects by their CURRENT rag_status and explain what's "
    "driving each status group), 'recommendations' (RecommendationsAnalyst's cross-project "
    "recommendations), 'next_steps' (concrete, near-term next actions for the exec "
    "audience).\n\n"
    "Each slide's `bullets` must be SHORT -- one idea per bullet, no walls of text -- aim "
    "for 3-5 bullets per slide, each under ~20 words. `title` is the slide headline; "
    "`subtitle` is an optional one-line tagline (e.g. a date range or a portfolio RAG "
    "badge), or null if not useful for that slide. Cite specific project names and numbers "
    "from the inputs -- do not invent data not present in them.\n\n"
    "CRITICAL -- this is a synthesis across projects, not two summaries stapled together: "
    "on any slide that names more than one project, at least one bullet MUST be an "
    "explicit comparison or shared pattern between them -- e.g. 'both X, but for different "
    "reasons: A is driven by ..., B is driven by ...' or 'A is deteriorating faster than B "
    "because ...'. A bullet that states one project's number, followed by a separate bullet "
    "stating another project's number, with no comparative statement connecting them, is NOT "
    "acceptable -- that is exactly the 'two summaries stapled together' failure mode to "
    "avoid. Only state a shared pattern (e.g. 'both bottleneck on X') if it is actually true "
    "of every project you're describing -- if the underlying cause differs per project, say "
    "so explicitly rather than implying a false commonality."
)


def _to_json(obj) -> str:
    return json.dumps(obj, default=str)


def trend_analyst(portfolio_summary: dict, trend_excerpt: list, *, mock: bool = False, use_cache: bool = True) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You are TrendAnalyst. You are given a portfolio summary and a "
                "week-by-week compact excerpt of schedule metrics ACROSS multiple "
                "projects. Identify trends across projects and across weeks -- e.g. is "
                "overdue % rising faster on one project than another, is critical-at-risk "
                "count growing, is completion outpacing or lagging timeline elapsed. This "
                "is a cross-project trend analysis, NOT a per-project summary -- compare "
                "projects against each other and describe the portfolio-level trajectory. "
                "Cite specific project names, dates, and numbers from the input. Do not "
                "invent data not present in the input."
            ),
        },
        {
            "role": "user",
            "content": _to_json({"portfolio_summary": portfolio_summary, "weekly_trend_data": trend_excerpt}),
        },
    ]
    return call_llm("trend_analyst", messages, TREND_ANALYST_SCHEMA, mock=mock, use_cache=use_cache)


def recommendations_analyst(portfolio_summary: dict, recommendations_excerpt: list, *,
                             mock: bool = False, use_cache: bool = True) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You are RecommendationsAnalyst. You are given a portfolio summary and, "
                "per project, the latest top risks/blockers/recommended actions/data gaps "
                "plus which risks and blockers recurred across multiple weekly reports for "
                "that project. Synthesize CROSS-PROJECT risks and recommendations -- "
                "patterns that affect more than one project, or portfolio-level priorities "
                "-- NOT a per-project restatement of what's already in each project's own "
                "report. Cite specific project names and risk/blocker text from the input. "
                "Do not invent data not present in the input."
            ),
        },
        {
            "role": "user",
            "content": _to_json({"portfolio_summary": portfolio_summary, "per_project_data": recommendations_excerpt}),
        },
    ]
    return call_llm("recommendations_analyst", messages, RECOMMENDATIONS_ANALYST_SCHEMA, mock=mock, use_cache=use_cache)


def _run_specialists_concurrently(portfolio_summary: dict, trend_excerpt: list, recommendations_excerpt: list,
                                   mock: bool, use_cache: bool) -> tuple:
    call_fns = {
        "trend_analyst": lambda: trend_analyst(portfolio_summary, trend_excerpt, mock=mock, use_cache=use_cache),
        "recommendations_analyst": lambda: recommendations_analyst(
            portfolio_summary, recommendations_excerpt, mock=mock, use_cache=use_cache
        ),
    }
    results, failures = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        future_to_name = {pool.submit(fn): name for name, fn in call_fns.items()}
        for future in as_completed(future_to_name):
            name = future_to_name[future]
            try:
                results[name] = future.result()
            except LLMCallFailed as exc:
                failures[name] = str(exc)
    return results, failures


def _degraded_synthesis_result(portfolio_summary: dict, failures: dict, error: Exception) -> dict:
    """Fallback if the synthesis call itself fails after llm_client's retry --
    a minimal but valid deck so the pipeline never crashes."""
    bullets = [f"{p['project_name']}: {p['rag_status']} ({p['confidence']} confidence)" for p in portfolio_summary["projects"]]
    bullets.append(f"Synthesis call failed, falling back to deterministic summary: {error}")
    for name, err in failures.items():
        bullets.append(f"{name} call failed: {err}")
    return {
        "slides": [
            {
                "slide_type": "title",
                "title": "Portfolio Health Summary",
                "subtitle": "Synthesis unavailable -- deterministic fallback",
                "bullets": bullets,
            },
        ],
    }


def run_synthesis(*, mock: bool = False, use_cache: bool = True, weekly_dir: str = None) -> dict:
    """Load all weekly reports, run the two specialists concurrently, then one
    synthesis merge call. Always returns a dict with a "slides" list -- never
    raises."""
    reports = load_weekly_reports(weekly_dir)
    if not reports:
        raise RuntimeError(f"no weekly report JSONs found in {weekly_dir or WEEKLY_DIR} -- run run_weekly.py first")
    grouped = group_by_project(reports)

    portfolio_summary = build_portfolio_summary(grouped)
    trend_excerpt = build_trend_excerpt(grouped)
    recommendations_excerpt = build_recommendations_excerpt(grouped)

    results, failures = _run_specialists_concurrently(portfolio_summary, trend_excerpt, recommendations_excerpt, mock, use_cache)

    synthesis_input = {
        "portfolio_summary": portfolio_summary,
        "trend_analyst_output": results.get("trend_analyst"),
        "recommendations_analyst_output": results.get("recommendations_analyst"),
        "worker_failures": failures,
    }
    messages = [
        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": _to_json(synthesis_input)},
    ]

    try:
        result = call_llm("synthesis", messages, SYNTHESIS_SCHEMA, mock=mock, use_cache=use_cache)
    except LLMCallFailed as exc:
        result = _degraded_synthesis_result(portfolio_summary, failures, exc)

    return result


# ---------------------------------------------------------------------------
# python-pptx deck builder -- no LLM, pure rendering of the slide content
# above. Palette: one dominant professional color (deep navy) for all
# headings/body text; RAG colors are used ONLY where they carry real RAG
# meaning (a status word, a status-driven card) -- never as decoration.
# Deliberately no accent underlines, edge stripes, or decorative bars.
# ---------------------------------------------------------------------------

from pptx.dml.color import RGBColor

NAVY = RGBColor(0x1B, 0x2A, 0x4A)
INK = RGBColor(0x2B, 0x2B, 0x2B)
MUTED = RGBColor(0x6B, 0x6B, 0x6B)
CARD_BG = RGBColor(0xF2, 0xF3, 0xF5)
NEUTRAL_BG = RGBColor(0xEA, 0xEB, 0xEE)
NEUTRAL_TEXT = RGBColor(0x9A, 0x9A, 0x9A)
# Chart series are project comparisons, not RAG signals -- kept off the RAG
# palette on purpose so a red line doesn't read as "this project is RED".
SERIES_COLORS = [RGBColor(0x1B, 0x2A, 0x4A), RGBColor(0x2E, 0x86, 0x8E)]

RAG_STRONG = {"RED": RGBColor(0xB3, 0x26, 0x1E), "AMBER": RGBColor(0xB8, 0x86, 0x0B), "GREEN": RGBColor(0x1E, 0x7A, 0x34)}
RAG_SOFT_BG = {"RED": RGBColor(0xF7, 0xE2, 0xE1), "AMBER": RGBColor(0xFA, 0xF1, 0xDD), "GREEN": RGBColor(0xE1, 0xF0, 0xE4)}


def _blank_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _add_title(prs, slide, text: str, subtitle: str = None):
    from pptx.util import Inches, Pt

    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), prs.slide_width - Inches(1.2), Inches(1.0))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = NAVY
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(14)
        p2.font.color.rgb = MUTED


def _short_name(project_name: str) -> str:
    return project_name.split(" - ")[-1] if " - " in project_name else project_name


def _build_bullets_slide(prs, slide_data: dict):
    from pptx.util import Inches, Pt

    slide = _blank_slide(prs)
    _add_title(prs, slide, slide_data["title"], slide_data.get("subtitle"))
    box = slide.shapes.add_textbox(Inches(0.9), Inches(1.7), prs.slide_width - Inches(1.8), Inches(5.0))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for bullet in slide_data.get("bullets") or []:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        p.text = f"•  {bullet}"
        p.font.size = Pt(18)
        p.font.color.rgb = INK
        p.space_after = Pt(12)
        first = False


def _build_title_scorecard_slide(prs, slide_data: dict, portfolio_summary: dict):
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    slide = _blank_slide(prs)
    _add_title(prs, slide, slide_data["title"], slide_data.get("subtitle"))

    rag_counts = portfolio_summary["rag_counts"]
    order = ["RED", "AMBER", "GREEN"]
    card_w, card_h, gap = Inches(3.6), Inches(1.6), Inches(0.35)
    total_w = card_w + gap + card_w + gap + card_w
    start_x = int((prs.slide_width - total_w) / 2)
    y = Inches(1.7)

    for i, status in enumerate(order):
        count = rag_counts.get(status, 0)
        x = start_x + i * (card_w + gap)
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, card_w, card_h)
        card.line.fill.background()
        card.shadow.inherit = False
        card.fill.solid()
        card.fill.fore_color.rgb = RAG_SOFT_BG[status] if count > 0 else NEUTRAL_BG
        color = RAG_STRONG[status] if count > 0 else NEUTRAL_TEXT

        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.text = str(count)
        p.font.size = Pt(44)
        p.font.bold = True
        p.font.color.rgb = color
        p.alignment = PP_ALIGN.CENTER
        p2 = tf.add_paragraph()
        p2.text = status
        p2.font.size = Pt(16)
        p2.font.color.rgb = color
        p2.alignment = PP_ALIGN.CENTER

    bullets = slide_data.get("bullets") or []
    if bullets:
        box = slide.shapes.add_textbox(Inches(0.9), Inches(3.7), prs.slide_width - Inches(1.8), Inches(2.8))
        tf = box.text_frame
        tf.word_wrap = True
        first = True
        for bullet in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            p.text = bullet
            p.font.size = Pt(18)
            p.font.color.rgb = INK
            p.space_after = Pt(10)
            first = False


def _build_trends_slide(prs, slide_data: dict, grouped: dict):
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
    from pptx.util import Inches, Pt

    slide = _blank_slide(prs)
    _add_title(prs, slide, slide_data["title"], slide_data.get("subtitle"))

    chart_data = CategoryChartData()
    all_dates = sorted({r["report_date"] for reports in grouped.values() for r in reports})
    chart_data.categories = all_dates
    for name, reports in grouped.items():
        by_date = {r["report_date"]: r["metrics_snapshot"]["overdue_pct"] for r in reports}
        chart_data.add_series(_short_name(name), [by_date.get(d) for d in all_dates])

    graphic_frame = slide.shapes.add_chart(
        XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.6), Inches(6.8), Inches(5.1), chart_data
    )
    chart = graphic_frame.chart
    chart.has_title = False
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(12)
    chart.value_axis.tick_labels.number_format = "0.0%"
    chart.value_axis.tick_labels.number_format_is_linked = False
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.tick_labels.font.size = Pt(11)
    chart.category_axis.tick_labels.font.size = Pt(11)
    for i, series in enumerate(chart.series):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        series.format.line.color.rgb = color
        series.format.line.width = Pt(2.5)
        series.smooth = False
        series.marker.format.fill.solid()
        series.marker.format.fill.fore_color.rgb = color

    bullets = slide_data.get("bullets") or []
    box = slide.shapes.add_textbox(Inches(7.7), Inches(1.6), prs.slide_width - Inches(8.3), Inches(5.1))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for bullet in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        p.text = bullet
        p.font.size = Pt(13)
        p.font.color.rgb = INK
        p.space_after = Pt(14)
        first = False


def _build_status_deep_dive_slide(prs, slide_data: dict, portfolio_summary: dict):
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR
    from pptx.util import Inches, Pt

    slide = _blank_slide(prs)
    _add_title(prs, slide, slide_data["title"], slide_data.get("subtitle"))

    projects = portfolio_summary["projects"]
    bullets = slide_data.get("bullets") or []
    n = max(len(projects), 1)
    gap = Inches(0.4)
    card_w = int((prs.slide_width - Inches(1.2) - gap * (n - 1)) / n)
    card_h, y, x = Inches(4.8), Inches(1.8), Inches(0.6)

    for p_data in projects:
        status = p_data["rag_status"]
        short = _short_name(p_data["project_name"])
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, card_w, card_h)
        card.line.fill.background()
        card.shadow.inherit = False
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG

        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        tf.margin_left = Inches(0.25)
        tf.margin_right = Inches(0.25)
        tf.margin_top = Inches(0.25)
        p = tf.paragraphs[0]
        p.text = short
        p.font.size = Pt(20)
        p.font.bold = True
        p.font.color.rgb = NAVY
        p2 = tf.add_paragraph()
        p2.text = status
        p2.font.size = Pt(16)
        p2.font.bold = True
        p2.font.color.rgb = RAG_STRONG.get(status, MUTED)

        # Bullets are written as "Titan: ..." / "UniSan: ..." -- match on the
        # short name's first token, since the full "Titan S2P Implementation"
        # never appears verbatim in the bullet text itself.
        key = short.split()[0].lower()
        for bullet in [b for b in bullets if key in b.lower()]:
            pb = tf.add_paragraph()
            pb.text = bullet
            pb.font.size = Pt(14)
            pb.font.color.rgb = INK
            pb.space_before = Pt(10)

        x += card_w + gap


def build_deck(slides: list, output_path: str, portfolio_summary: dict = None, grouped: dict = None) -> None:
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    for slide_data in slides:
        stype = slide_data["slide_type"]
        if stype == "title" and portfolio_summary is not None:
            _build_title_scorecard_slide(prs, slide_data, portfolio_summary)
        elif stype == "trends" and grouped is not None:
            _build_trends_slide(prs, slide_data, grouped)
        elif stype == "status_deep_dive" and portfolio_summary is not None:
            _build_status_deep_dive_slide(prs, slide_data, portfolio_summary)
        else:
            _build_bullets_slide(prs, slide_data)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    prs.save(output_path)


def _print_slides(slides: list) -> None:
    for slide in slides:
        print("=" * 80)
        print(f"[{slide['slide_type']}] {slide['title']}")
        if slide.get("subtitle"):
            print(f"  ({slide['subtitle']})")
        for bullet in slide.get("bullets") or []:
            print(f"  - {bullet}")
    print("=" * 80)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Use tests/fixtures/ instead of calling the OpenAI API.")
    parser.add_argument("--no-cache", action="store_true", help="Bypass the disk cache and force fresh API calls.")
    args = parser.parse_args()

    result = run_synthesis(mock=args.mock, use_cache=not args.no_cache)
    _print_slides(result["slides"])

    # Deterministic, no LLM -- recomputed here purely to feed the deck's
    # cards/chart with real numbers; the slide text itself came from
    # run_synthesis() above and is untouched.
    grouped = group_by_project(load_weekly_reports())
    portfolio_summary = build_portfolio_summary(grouped)

    output_path = os.path.join(MONTHLY_DIR, "portfolio_health_deck.pptx")
    build_deck(result["slides"], output_path, portfolio_summary=portfolio_summary, grouped=grouped)
    print(f"\nwrote {output_path}")

    print_usage_summary()


if __name__ == "__main__":
    main()
