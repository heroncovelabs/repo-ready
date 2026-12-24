"""Unit tests for repo_ready.csv_profiler_m23_c09."""

from __future__ import annotations

import json

import pytest

from repo_ready.csv_profiler_m23_c09 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def _issues(report, kind):
    return [i for i in report["issues"] if i["type"] == kind]


def test_mixed_types_and_bounds():
    text = "id,price,active,name\n1,1.5,true,ann\n2,2,False,bob\n3,,true,ann\n"
    report = profile_csv(text)

    assert report["dialect"] == {"delimiter": ","}
    assert report["header_line"] == 1
    assert report["row_count"] == 3
    assert [c["name"] for c in report["columns"]] == ["id", "price", "active", "name"]
    assert [c["index"] for c in report["columns"]] == [0, 1, 2, 3]

    ident = _col(report, "id")
    assert ident["type"] == "int"
    assert (ident["min"], ident["max"]) == (1, 3)
    assert ident["null_count"] == 0 and ident["null_rate"] == 0.0
    assert ident["distinct_count"] == 3

    price = _col(report, "price")
    assert price["type"] == "float"
    assert (price["min"], price["max"]) == (1.5, 2.0)
    assert price["null_count"] == 1
    assert price["null_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert price["distinct_count"] == 2

    active = _col(report, "active")
    assert active["type"] == "bool"
    assert (active["min"], active["max"]) == (None, None)

    name = _col(report, "name")
    assert name["type"] == "string"
    assert (name["min"], name["max"]) == ("ann", "bob")
    assert name["distinct_count"] == 2


def test_int_and_float_mixed_column_is_float():
    report = profile_csv("x\n1\n2.5\n")
    assert _col(report, "x")["type"] == "float"
    assert _issues(report, "type_drift") == []


def test_mixed_text_column_is_string_without_drift():
    report = profile_csv("x\nabc\n1\nzz\n")
    # int is a single value out of three, so it is not a dominant kind.
    assert _col(report, "x")["type"] == "string"
    assert _issues(report, "type_drift") == []


def test_type_drift_reports_exact_line():
    text = "n\n1\n2\nnot-a-number\n4\n"
    report = profile_csv(text)
    assert _col(report, "n")["type"] == "string"
    drift = _issues(report, "type_drift")
    assert len(drift) == 1
    assert drift[0]["line"] == 4
    assert drift[0]["column"] == "n"
    assert drift[0]["expected"] == "int"
    assert drift[0]["actual"] == "string"
    assert drift[0]["value"] == "not-a-number"


def test_ragged_rows_report_exact_lines():
    text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
    report = profile_csv(text)
    ragged = _issues(report, "ragged_row")
    assert ragged == [
        {"type": "ragged_row", "line": 3, "expected": 3, "actual": 2},
        {"type": "ragged_row", "line": 4, "expected": 3, "actual": 4},
    ]
    # Missing cell of the short row counts as null; extra cell is ignored.
    assert _col(report, "c")["null_count"] == 1
    assert report["row_count"] == 3


def test_blank_lines_are_skipped_and_keep_line_numbers():
    text = "a,b\n1,2\n\n3\n"
    report = profile_csv(text)
    assert report["row_count"] == 2
    ragged = _issues(report, "ragged_row")
    assert ragged == [{"type": "ragged_row", "line": 4, "expected": 2, "actual": 1}]


def test_quoted_multiline_record_reports_start_line():
    text = 'a,b\n"x\ny",1\n2\n'
    report = profile_csv(text)
    ragged = _issues(report, "ragged_row")
    assert ragged == [{"type": "ragged_row", "line": 4, "expected": 2, "actual": 1}]


def test_duplicate_headers_are_reported_once_per_name():
    report = profile_csv("id,name,id,name,other\n1,a,2,b,3\n")
    dupes = _issues(report, "duplicate_header")
    assert dupes == [
        {"type": "duplicate_header", "line": 1, "column": "id", "indices": [0, 2]},
        {"type": "duplicate_header", "line": 1, "column": "name", "indices": [1, 3]},
    ]
    assert [c["name"] for c in report["columns"]] == ["id", "name", "id", "name", "other"]


def test_high_null_column_default_threshold():
    text = "a,b\n1,\n2,\n3,x\n"
    report = profile_csv(text)
    high = _issues(report, "high_null")
    assert len(high) == 1
    assert (high[0]["column"], high[0]["index"]) == ("b", 1)
    assert high[0]["null_rate"] == pytest.approx(2 / 3, abs=1e-6)


def test_high_null_threshold_is_configurable():
    text = "a,b\n1,\n2,x\n"
    assert _issues(profile_csv(text), "high_null") == []
    assert len(_issues(profile_csv(text, high_null_threshold=0.25), "high_null")) == 1


def test_empty_input():
    report = profile_csv("")
    assert report == {
        "dialect": {"delimiter": ","},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "issues": [],
    }


def test_whitespace_only_input_is_empty():
    report = profile_csv("\n\n  \n")
    assert report["row_count"] == 0
    assert report["columns"] == []


def test_header_only_has_zero_rates():
    report = profile_csv("a,b\n")
    assert report["row_count"] == 0
    col = _col(report, "a")
    assert col["null_rate"] == 0.0
    assert col["type"] == "string"
    assert (col["min"], col["max"]) == (None, None)


def test_iso_dates_are_detected_and_bounded():
    text = "when,n\n2024-01-05,1\n2023-12-31,2\n,3\n2024-02-29,4\n"
    report = profile_csv(text)
    when = _col(report, "when")
    assert when["type"] == "iso_date"
    assert (when["min"], when["max"]) == ("2023-12-31", "2024-02-29")
    assert when["null_count"] == 1
    assert _issues(report, "type_drift") == []


def test_invalid_iso_date_is_string():
    report = profile_csv("d\n2024-02-30\n2024-01-01\n")
    assert _col(report, "d")["type"] == "string"


def test_iso_date_drift():
    report = profile_csv("d\n2024-01-01\n2024-01-02\nyesterday\n")
    drift = _issues(report, "type_drift")
    assert [(d["line"], d["expected"], d["actual"]) for d in drift] == [
        (4, "iso_date", "string")
    ]


def test_delimiter_sniffing_semicolon_and_tab():
    semi = profile_csv("a;b;c\n1;2;3\n4;5;6\n")
    assert semi["dialect"] == {"delimiter": ";"}
    assert _col(semi, "c")["type"] == "int"

    tab = profile_csv("a\tb\n1\t2\n")
    assert tab["dialect"] == {"delimiter": "\t"}


def test_explicit_delimiter_overrides_sniffing():
    report = profile_csv("a|b,c\n1|2,3\n", delimiter="|")
    assert report["dialect"] == {"delimiter": "|"}
    assert [c["name"] for c in report["columns"]] == ["a", "b,c"]


def test_bom_is_stripped_from_header():
    report = profile_csv("\ufeffid,v\n1,2\n")
    assert report["columns"][0]["name"] == "id"


def test_distinct_counts_ignore_nulls():
    report = profile_csv("c,d\nx,1\n,2\nx,3\ny,4\n")
    col = _col(report, "c")
    assert col["distinct_count"] == 2
    assert col["null_count"] == 1


def test_report_is_json_serialisable_and_deterministic():
    text = "id,val,when\n1,1.5,2024-01-01\n2,,2024-01-02\n3,x,\n4\n"
    first = profile_csv(text)
    second = profile_csv(text)
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    json.dumps(first)


def test_malformed_csv_raises_value_error():
    with pytest.raises(ValueError, match="malformed CSV"):
        profile_csv('a,b\n"unterminated\n')


def test_non_string_text_raises_type_error():
    with pytest.raises(TypeError):
        profile_csv(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", ",,", "ab"])
def test_bad_delimiter_raises(bad):
    with pytest.raises(ValueError, match="delimiter"):
        profile_csv("a,b\n", delimiter=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_threshold_out_of_range_raises(bad):
    with pytest.raises(ValueError, match="high_null_threshold"):
        profile_csv("a\n1\n", high_null_threshold=bad)


def test_threshold_wrong_type_raises():
    with pytest.raises(TypeError):
        profile_csv("a\n1\n", high_null_threshold="0.5")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        profile_csv("a\n1\n", high_null_threshold=True)  # type: ignore[arg-type]
