"""Load and normalize both project plan layouts into one common schema.

Handles: Excel serial dates, #REF / #UNPARSEABLE cells, blanks, variance
strings like "-8d", and duplicate rollup rows at different hierarchy levels.
Never raises on a missing or unexpected column -- records a data-quality
warning and continues.
"""

import math
import os
import re

import pandas as pd

EXCEL_EPOCH = pd.Timestamp("1899-12-30")

# Columns every layout is expected to carry (see CLAUDE.md). Missing ones
# are recorded as data-quality warnings, not exceptions.
CORE_REQUIRED_COLUMNS = [
    "Task Name", "Status", "Ancestors", "% Complete", "Start Date",
    "End Date", "Duration", "Predecessors", "Total Float", "Critical ?",
    "Schedule Health",
]

# Fields present under two different names depending on layout (B's plan
# has a "2" suffixed secondary baseline that carries the real per-task
# variance; S2P has a single unsuffixed set). First present wins per row.
COALESCE_CANDIDATES = {
    "baseline_start": ["Baseline Start2", "Baseline Start"],
    "baseline_finish": ["Baseline Finish2", "Baseline Finish"],
    "variance_days": ["Variance2", "Variance"],
}

RAG_MAP = {"red": "Red", "amber": "Amber", "yellow": "Amber", "green": "Green"}

BLANK_TOKENS = {"", "#UNPARSEABLE", "NAN", "NONE"}

COMMON_SCHEMA_COLUMNS = [
    "source_file", "project_name", "ancestors_level", "task_name", "status",
    "pct_complete", "start_date", "end_date", "duration_days",
    "predecessors_raw", "has_ref_error", "total_float", "is_critical",
    "on_hold", "not_applicable", "baseline_start", "baseline_finish",
    "variance_days", "schedule_health", "rag_explicit", "status_comment",
    "assigned_to", "phase_milestone", "is_duplicate_rollup",
]


def clean_str(value):
    """Return a stripped string, or None for blank/NaN/#UNPARSEABLE cells."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    s = str(value).strip()
    if s.upper() in BLANK_TOKENS:
        return None
    return s


def parse_excel_date(value):
    """Convert an Excel serial number, datetime, or date string to a Timestamp."""
    if value is None:
        return pd.NaT
    if isinstance(value, float) and math.isnan(value):
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        return value
    if hasattr(value, "year") and hasattr(value, "month"):  # datetime.datetime/date
        return pd.Timestamp(value)
    if isinstance(value, bool):
        return pd.NaT
    if isinstance(value, (int, float)):
        try:
            return EXCEL_EPOCH + pd.Timedelta(days=float(value))
        except (OverflowError, ValueError):
            return pd.NaT
    if isinstance(value, str):
        s = value.strip()
        if s.upper() in BLANK_TOKENS or s == "#REF":
            return pd.NaT
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            try:
                return EXCEL_EPOCH + pd.Timedelta(days=float(s))
            except (OverflowError, ValueError):
                return pd.NaT
        parsed = pd.to_datetime(s, errors="coerce")
        return pd.NaT if pd.isna(parsed) else parsed
    return pd.NaT


def parse_day_count(value):
    """Parse variance/duration/float values like "-8d", "6d", "170d", 0, NaN."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if s.upper() in BLANK_TOKENS or "#REF" in s.upper():
            return None
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[dD]?", s)
        return float(m.group(1)) if m else None
    return None


def parse_pct_complete(value):
    """Parse % Complete, tolerating either a 0-1 fraction or a 0-100 percentage."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v / 100.0 if v > 1.0001 else v


def parse_bool_flag(value):
    """Blank/NaN -> False; anything truthy (True, "true", "yes", 1) -> True."""
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "y")
    return False


def normalize_rag(value):
    """Map raw Schedule Health / RAG text (Red/Amber/Yellow/Green) to Red/Amber/Green."""
    s = clean_str(value)
    if s is None:
        return None
    return RAG_MAP.get(s.lower())


def get_col(df: pd.DataFrame, name: str) -> pd.Series:
    """Column by name, or an all-None Series of the right length if absent."""
    if name in df.columns:
        return df[name]
    return pd.Series([None] * len(df), index=df.index)


def coalesce(df: pd.DataFrame, names: list) -> pd.Series:
    """First non-null value across candidate columns, in priority order."""
    cols = [df[n] for n in names if n in df.columns]
    if not cols:
        return pd.Series([None] * len(df), index=df.index)
    out = cols[0]
    for c in cols[1:]:
        out = out.combine_first(c)
    return out


def _build_parent_positions(levels: pd.Series) -> list:
    """For each row (by position, in original sheet order), find the nearest
    preceding row with a strictly smaller Ancestors level -- i.e. its outline
    parent. The Ancestors column is only a depth number, not a parent pointer,
    so the parent has to be reconstructed from row order + level, the same
    way the source planning tool would have rendered the indented outline.
    Rows with an unparsable level get no parent (hierarchy unknown for them).
    """
    parent_pos = [None] * len(levels)
    stack = []  # list of (level, position), strictly increasing levels
    for pos, level in enumerate(levels):
        if pd.isna(level):
            continue
        level = int(level)
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent_pos[pos] = stack[-1][1] if stack else None
        stack.append((level, pos))
    return parent_pos


def _ancestor_positions(pos: int, parent_pos: list) -> set:
    """All positions above `pos` in its outline branch (parent, grandparent, ...)."""
    ancestors = set()
    p = parent_pos[pos]
    while p is not None and p not in ancestors:
        ancestors.add(p)
        p = parent_pos[p]
    return ancestors


def _flag_duplicate_rollups(out: pd.DataFrame) -> pd.Series:
    """Flag a task name as a duplicate rollup only when it recurs *within the
    same outline branch* -- one row is a literal ancestor of the other, e.g. a
    phase-level summary row whose lone child restates the phase's own name.
    Same-named tasks that live under different modules/phases (disjoint
    branches, e.g. a repeated task-template name reused per module) are
    distinct tasks and must NOT be flagged, even though they share a name and
    appear at the same or different hierarchy levels.
    """
    parent_pos = _build_parent_positions(out["ancestors_level"])
    flagged = [False] * len(out)

    named = out.dropna(subset=["task_name"])
    for _, group in named.groupby("task_name"):
        positions = sorted(group.index.tolist())
        if len(positions) < 2:
            continue
        ancestor_sets = {p: _ancestor_positions(p, parent_pos) for p in positions}
        for i, a in enumerate(positions):
            for b in positions[i + 1:]:
                if a in ancestor_sets[b] or b in ancestor_sets[a]:
                    flagged[a] = True
                    flagged[b] = True

    return pd.Series(flagged, index=out.index)


def combine_text(df: pd.DataFrame, cols: list) -> pd.Series:
    """Concatenate the non-blank text across several free-text columns."""
    def combine_row(row):
        parts = [v for v in (clean_str(row.get(c)) for c in cols) if v]
        return "; ".join(parts) if parts else None
    return df.apply(combine_row, axis=1)


def find_data_sheet(path: str) -> str:
    """Pick the sheet that looks like the task table (has Task Name + Status)."""
    xl = pd.ExcelFile(path)
    for sheet in xl.sheet_names:
        header_cols = set(xl.parse(sheet, nrows=0).columns.astype(str))
        if "Task Name" in header_cols and "Status" in header_cols:
            return sheet
    raise ValueError(f"No sheet with Task Name/Status columns found in {path}")


def _derive_project_name(df: pd.DataFrame, warnings: list, source_file: str):
    if "Task Name" not in df.columns or len(df) == 0:
        warnings.append(f"{source_file}: could not determine project_name (missing Task Name)")
        return None
    if "Ancestors" in df.columns:
        anc_numeric = pd.to_numeric(df["Ancestors"], errors="coerce")
        if anc_numeric.notna().any():
            root_idx = anc_numeric.idxmin()
            return clean_str(df.loc[root_idx, "Task Name"])
    return clean_str(df["Task Name"].iloc[0])


def normalize_dataframe(df: pd.DataFrame, source_file: str):
    """Normalize one raw sheet into the common schema. Returns (df, warnings)."""
    warnings = []

    for col in CORE_REQUIRED_COLUMNS:
        if col not in df.columns:
            warnings.append(f"{source_file}: missing expected column '{col}'")

    for label, candidates in COALESCE_CANDIDATES.items():
        if not any(c in df.columns for c in candidates):
            warnings.append(f"{source_file}: missing all candidate columns {candidates} for '{label}'")

    project_name = _derive_project_name(df, warnings, source_file)

    out = pd.DataFrame({
        "source_file": source_file,
        "project_name": project_name,
        "ancestors_level": pd.to_numeric(get_col(df, "Ancestors"), errors="coerce"),
        "task_name": get_col(df, "Task Name").map(clean_str),
        "status": get_col(df, "Status").map(clean_str),
        "pct_complete": get_col(df, "% Complete").map(parse_pct_complete),
        "start_date": get_col(df, "Start Date").map(parse_excel_date),
        "end_date": get_col(df, "End Date").map(parse_excel_date),
        "duration_days": get_col(df, "Duration").map(parse_day_count),
        "predecessors_raw": get_col(df, "Predecessors").map(clean_str),
        "has_ref_error": get_col(df, "Predecessors").map(
            lambda v: isinstance(v, str) and "#REF" in v.upper()
        ),
        "total_float": get_col(df, "Total Float").map(parse_day_count),
        "is_critical": get_col(df, "Critical ?").map(parse_bool_flag),
        "on_hold": get_col(df, "On Hold?").map(parse_bool_flag),
        "not_applicable": get_col(df, "Not Applicable?").map(parse_bool_flag),
        "baseline_start": coalesce(df, COALESCE_CANDIDATES["baseline_start"]).map(parse_excel_date),
        "baseline_finish": coalesce(df, COALESCE_CANDIDATES["baseline_finish"]).map(parse_excel_date),
        "variance_days": coalesce(df, COALESCE_CANDIDATES["variance_days"]).map(parse_day_count),
        "schedule_health": get_col(df, "Schedule Health").map(normalize_rag),
        "rag_explicit": get_col(df, "RAG").map(normalize_rag),
        "status_comment": combine_text(df, ["Status Comment", "Comments"]),
        "assigned_to": get_col(df, "Assigned To").map(clean_str),
        "phase_milestone": get_col(df, "Phase/Milestone").map(clean_str),
    })

    out["is_duplicate_rollup"] = _flag_duplicate_rollups(out)

    n_ref = int(out["has_ref_error"].sum())
    if n_ref:
        sample = out.loc[out["has_ref_error"], "task_name"].head(5).tolist()
        warnings.append(f"{source_file}: {n_ref} row(s) with '#REF' in Predecessors, e.g. {sample}")

    n_dup = int(out["is_duplicate_rollup"].sum())
    if n_dup:
        dup_names = sorted(out.loc[out["is_duplicate_rollup"], "task_name"].unique())
        warnings.append(
            f"{source_file}: {n_dup} duplicate rollup row(s) detected "
            f"({len(dup_names)} task name(s) echoed within the same outline branch)"
        )

    for col_name, candidates in [("Schedule Health", ["Schedule Health"]), ("RAG", ["RAG"])]:
        raw = get_col(df, candidates[0]).map(clean_str).dropna()
        unknown = sorted({v for v in raw.unique() if v.lower() not in RAG_MAP})
        if unknown:
            warnings.append(f"{source_file}: unrecognized {col_name} value(s): {unknown}")

    consumed = {
        "Ancestors", "Task Name", "Status", "% Complete", "Start Date", "End Date",
        "Duration", "Predecessors", "Total Float", "Critical ?", "On Hold?",
        "Not Applicable?", "Baseline Start2", "Baseline Start", "Baseline Finish2",
        "Baseline Finish", "Variance2", "Variance", "Schedule Health", "RAG",
        "Status Comment", "Comments", "Assigned To", "Phase/Milestone",
    }
    for col in df.columns:
        if col in consumed:
            continue
        series = df[col].dropna()
        if len(series) and series.astype(str).str.strip().str.upper().eq("#UNPARSEABLE").all():
            warnings.append(f"{source_file}: column '{col}' is entirely '#UNPARSEABLE' -- ignored")

    return out[COMMON_SCHEMA_COLUMNS], warnings


def load_project_plan(path: str, sheet_name: str = None):
    """Load and normalize one project plan Excel file. Returns (df, warnings)."""
    source_file = os.path.basename(path)
    if sheet_name is None:
        sheet_name = find_data_sheet(path)
    df_raw = pd.read_excel(path, sheet_name=sheet_name, header=0, dtype=object)
    return normalize_dataframe(df_raw, source_file=source_file)


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    for fname in sorted(os.listdir(data_dir)):
        if not fname.lower().endswith(".xlsx"):
            continue
        path = os.path.join(data_dir, fname)
        df, warnings = load_project_plan(path)
        print("=" * 100)
        print(fname)
        print(f"project_name: {df['project_name'].iloc[0] if len(df) else None}")
        print(f"rows: {len(df)}  columns: {list(df.columns)}")
        print(f"schedule_health counts:\n{df['schedule_health'].value_counts(dropna=False)}")
        print(f"date range: {df['start_date'].min()} .. {df['end_date'].max()}")
        print(f"data-quality warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  - {w}")
        print()
