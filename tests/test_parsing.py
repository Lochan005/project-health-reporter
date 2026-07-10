"""Tests for Excel date conversion and variance/duration string parsing."""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from parser import (
    clean_str,
    load_project_plan,
    normalize_dataframe,
    normalize_rag,
    parse_bool_flag,
    parse_day_count,
    parse_excel_date,
    parse_pct_complete,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def test_excel_serial_date_matches_known_value():
    # 46064 is the real Project Plan B start-date serial (verified against
    # the source Excel file: it opens as 11-Feb-2026).
    assert parse_excel_date(46064) == pd.Timestamp("2026-02-11")


def test_excel_serial_date_from_string():
    assert parse_excel_date("46064") == pd.Timestamp("2026-02-11")


def test_datetime_value_passes_through():
    ts = pd.Timestamp("2026-05-03")
    assert parse_excel_date(ts) == ts


def test_date_string_is_parsed():
    assert parse_excel_date("2026-05-03") == pd.Timestamp("2026-05-03")


def test_blank_and_garbage_dates_become_nat():
    assert pd.isna(parse_excel_date(None))
    assert pd.isna(parse_excel_date(float("nan")))
    assert pd.isna(parse_excel_date(""))
    assert pd.isna(parse_excel_date("#UNPARSEABLE"))
    assert pd.isna(parse_excel_date("#REF"))
    assert pd.isna(parse_excel_date("not a date"))


def test_variance_strings_parse_to_signed_int():
    assert parse_day_count("-8d") == -8.0
    assert parse_day_count("6d") == 6.0
    assert parse_day_count("0") == 0.0
    assert parse_day_count("170d") == 170.0
    assert parse_day_count(0) == 0.0
    assert parse_day_count(-2.0) == -2.0


def test_variance_blank_and_ref_return_none():
    assert parse_day_count(None) is None
    assert parse_day_count(float("nan")) is None
    assert parse_day_count("") is None
    assert parse_day_count("#REF") is None
    assert parse_day_count("3, #REF") is None


def test_pct_complete_handles_fraction_and_percentage():
    assert parse_pct_complete(0.44) == 0.44
    assert parse_pct_complete(1) == 1.0
    assert parse_pct_complete(44) == 0.44
    assert parse_pct_complete(None) is None


def test_bool_flag_defaults_false_on_blank():
    assert parse_bool_flag(True) is True
    assert parse_bool_flag(None) is False
    assert parse_bool_flag(float("nan")) is False
    assert parse_bool_flag("true") is True
    assert parse_bool_flag("Yes") is True


def test_clean_str_nulls_blank_tokens():
    assert clean_str(None) is None
    assert clean_str(float("nan")) is None
    assert clean_str("#UNPARSEABLE") is None
    assert clean_str("  Contract Sign Off  ") == "Contract Sign Off"


def test_normalize_rag_maps_yellow_to_amber():
    assert normalize_rag("Yellow") == "Amber"
    assert normalize_rag("red") == "Red"
    assert normalize_rag("Green") == "Green"
    assert normalize_rag(None) is None
    assert normalize_rag("Purple") is None


def test_load_project_plan_b_has_no_exceptions_and_known_shape():
    path = os.path.join(DATA_DIR, "Project Plan B.xlsx")
    df, warnings = load_project_plan(path)
    assert len(df) == 383
    assert df["project_name"].iloc[0] == "Zycus - UniSan S2P Implementation"
    assert any("#REF" in w for w in warnings)


def test_load_s2p_project_has_no_exceptions_and_known_shape():
    path = os.path.join(DATA_DIR, "S2P Project.xlsx")
    df, warnings = load_project_plan(path)
    assert len(df) == 493
    assert df["project_name"].iloc[0] == "Zycus - Titan S2P Implementation"
    assert "Amber" in df["schedule_health"].dropna().unique()


def _synthetic_plan(rows):
    """rows: list of (ancestors_level, task_name) tuples in outline order."""
    return pd.DataFrame({
        "Ancestors": [r[0] for r in rows],
        "Task Name": [r[1] for r in rows],
        "Status": ["Not Started"] * len(rows),
    })


def test_same_name_under_different_parent_branches_is_not_flagged():
    # "Setup" recurs under two sibling modules -- a reused task template,
    # not a rollup echo, since neither occurrence is nested under the other.
    raw = _synthetic_plan([
        (0, "Root"),
        (1, "Module A"),
        (2, "Setup"),
        (1, "Module B"),
        (2, "Setup"),
    ])
    out, _ = normalize_dataframe(raw, source_file="synthetic.xlsx")
    setup_rows = out[out["task_name"] == "Setup"]
    assert len(setup_rows) == 2
    assert not setup_rows["is_duplicate_rollup"].any()


def test_parent_echoed_by_sole_child_is_flagged():
    # The phase-level row's only child restates the phase's own name --
    # the classic rollup-echo pattern -- so both rows should be flagged.
    raw = _synthetic_plan([
        (0, "Root"),
        (1, "Contract Sign Off"),
        (2, "Contract Sign Off"),
    ])
    out, _ = normalize_dataframe(raw, source_file="synthetic.xlsx")
    echo_rows = out[out["task_name"] == "Contract Sign Off"]
    assert len(echo_rows) == 2
    assert echo_rows["is_duplicate_rollup"].all()
