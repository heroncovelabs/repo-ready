import json

import pytest

from repo_ready.csv_profiler_d27n2_113 import (
    detect_delimiter,
    profile_csv,
    to_json,
)


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


# C1: per-column types, null rates, distinct counts and bounds.


def test_mixed_types_are_inferred_per_column():
    text = (
        "i,f,b,d,s\n"
        "1,1.5,true,2024-01-02,apple\n"
        "2,2,False,2024-03-04,banana\n"
        "3,-4e2,TRUE,2023-12-31,cherry\n"
    )
    report = profile_csv(text)
    assert _col(report, "i")["type"] == "int"
    assert _col(report, "f")["type"] == "float"
    assert _col(report, "b")["type"] == "bool"
    assert _col(report, "d")["type"] == "iso_date"
    assert _col(report, "s")["type"] == "string"
    assert report["findings"]["type_drift"] == []


def test_int_counts_as_float_once_column_holds_a_float():
    report = profile_csv("v\n1\n2.5\n3\n")
    col = _col(report, "v")
    assert col["type"] == "float"
    assert col["min"] == 1.0
    assert col["max"] == 3.0
    assert report["findings"]["type_drift"] == []


def test_null_rate_distinct_count_and_bounds():
    text = "n,s\n5,b\n,a\n-2,b\n7,\n"
    report = profile_csv(text)
    n = _col(report, "n")
    assert n["null_count"] == 1
    assert n["null_rate"] == pytest.approx(0.25)
    assert n["distinct_count"] == 3
    assert n["min"] == -2
    assert n["max"] == 7
    s = _col(report, "s")
    assert s["null_count"] == 1
    assert s["distinct_count"] == 2
    assert s["min"] == "a"
    assert s["max"] == "b"


def test_uses_stdlib_csv_quoting_and_multiline_fields():
    text = 'name,note\n"Smith, J","line one\nline two"\n'
    report = profile_csv(text)
    assert report["row_count"] == 1
    assert _col(report, "name")["distinct_count"] == 1
    assert _col(report, "note")["type"] == "string"


# C2: exact line numbers for ragged rows, duplicate headers, high nulls, drift.


def test_ragged_rows_report_exact_lines_short_and_long():
    text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
    report = profile_csv(text)
    assert report["findings"]["ragged_rows"] == [
        {"line": 3, "expected": 3, "actual": 2},
        {"line": 4, "expected": 3, "actual": 4},
    ]


def test_blank_lines_are_skipped_but_still_counted_for_line_numbers():
    text = "a,b\n\n1,2\n\n3\n"
    report = profile_csv(text)
    assert report["row_count"] == 2
    assert report["findings"]["ragged_rows"] == [
        {"line": 5, "expected": 2, "actual": 1},
    ]


def test_multiline_record_is_reported_at_its_starting_line():
    text = 'a,b\n"x\ny",2\n3\n'
    report = profile_csv(text)
    assert report["findings"]["ragged_rows"] == [
        {"line": 4, "expected": 2, "actual": 1},
    ]


def test_duplicate_headers_are_reported_with_columns_and_header_line():
    report = profile_csv("id,name,id\n1,a,2\n")
    assert report["findings"]["duplicate_headers"] == [
        {"name": "id", "columns": [0, 2], "header_line": 1},
    ]


def test_high_null_column_reports_header_line_and_all_empty_lines():
    # Column "x" (index 1): line 2 is empty, line 3 is a short row missing
    # the cell, line 4 holds only whitespace, line 5 is present, line 6 empty.
    text = "a,x\n1,\n2\n3,  \n4,5\n,\n"
    report = profile_csv(text)
    col = _col(report, "x")
    assert col["header_line"] == 1
    assert col["empty_lines"] == [2, 3, 4, 6]
    assert report["findings"]["high_null_columns"] == [
        {
            "name": "x",
            "index": 1,
            "null_rate": pytest.approx(0.8),
            "header_line": 1,
            "empty_lines": [2, 3, 4, 6],
        }
    ]
    assert report["findings"]["ragged_rows"] == [
        {"line": 3, "expected": 2, "actual": 1},
    ]


def test_high_null_threshold_is_inclusive_and_configurable():
    text = "a,b\n1,\n2,3\n"
    # Column b has a null rate of exactly 0.5, which meets the default 0.5.
    flagged = profile_csv(text)["findings"]["high_null_columns"]
    assert [c["name"] for c in flagged] == ["b"]
    assert profile_csv(text, high_null_threshold=0.6)["findings"]["high_null_columns"] == []
    flagged = profile_csv(text, high_null_threshold=0.5)["findings"]["high_null_columns"]
    assert [c["name"] for c in flagged] == ["b"]


def test_high_null_column_missing_cells_in_short_rows_are_empty_lines():
    text = "a,b,c\n1,2,3\n4\n5,6\n"
    report = profile_csv(text)
    assert _col(report, "b")["empty_lines"] == [3]
    assert _col(report, "c")["empty_lines"] == [3, 4]
    assert _col(report, "c")["header_line"] == 1


def test_type_drift_in_short_column_is_reported_with_line():
    report = profile_csv("v\n1\n2\nx\n3\n")
    assert _col(report, "v")["type"] == "int"
    assert report["findings"]["type_drift"] == [
        {
            "line": 4,
            "column": "v",
            "index": 0,
            "value": "x",
            "expected_type": "int",
            "actual_type": "string",
        }
    ]


def test_type_drift_reports_each_non_matching_cell_with_line():
    text = "a,b\n1,2024-01-01\n2.5,2024-01-02\n3,oops\n4,2024-03-04\n5,2024-05-06\n6,2024-13-40\n"
    report = profile_csv(text)
    assert _col(report, "b")["type"] == "iso_date"
    drift = report["findings"]["type_drift"]
    assert [(d["line"], d["column"], d["value"]) for d in drift] == [
        (4, "b", "oops"),
        (7, "b", "2024-13-40"),
    ]


def test_drift_is_not_reported_for_int_cells_of_a_float_column():
    report = profile_csv("v\n1.5\n2\n3\n")
    assert report["findings"]["type_drift"] == []


def test_tie_between_types_prefers_the_more_general_type():
    report = profile_csv("v\n1\nx\n")
    col = _col(report, "v")
    assert col["type"] == "string"
    assert report["findings"]["type_drift"][0]["line"] == 2


# C3: deterministic, JSON-serializable, column order.


def test_report_is_json_serializable_and_stable():
    text = "z,a,m\n1,x,2024-01-01\n,y,\n"
    first = profile_csv(text)
    second = profile_csv(text)
    assert first == second
    assert to_json(first) == to_json(second)
    assert json.loads(to_json(first)) == json.loads(json.dumps(first))


def test_columns_are_sorted_by_header_order():
    report = profile_csv("z,a,m\n1,2,3\n")
    assert [c["name"] for c in report["columns"]] == ["z", "a", "m"]
    assert [c["index"] for c in report["columns"]] == [0, 1, 2]


def test_non_finite_numbers_are_strings_not_floats():
    report = profile_csv("v\n1e999\n2\n")
    col = _col(report, "v")
    assert col["type"] == "string"
    json.dumps(report, allow_nan=False)


def test_dialect_is_detected_and_reported():
    report = profile_csv("a;b;c\n1;2;3\n")
    assert report["dialect"]["delimiter"] == ";"
    assert detect_delimiter("a|b\n") == "|"
    assert detect_delimiter("plain\n") == ","
    assert profile_csv("a|b\n1|2\n", delimiter=",")["columns"][0]["name"] == "a|b"


# C4: empty inputs, ISO dates and mixed types.


def test_empty_input_gives_empty_report():
    report = profile_csv("")
    assert report["columns"] == []
    assert report["header_line"] is None
    assert report["row_count"] == 0
    assert report["findings"] == {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }


def test_whitespace_only_input_is_empty():
    report = profile_csv("\n\n   \n")
    assert report["header_line"] is None
    assert report["columns"] == []
    assert report["row_count"] == 0


def test_header_only_input_has_no_rows():
    report = profile_csv("a,b\n")
    assert report["row_count"] == 0
    assert [c["type"] for c in report["columns"]] == ["string", "string"]
    assert all(c["null_rate"] == 0.0 for c in report["columns"])
    assert report["findings"]["high_null_columns"] == []


def test_iso_dates_are_detected_and_bounded_chronologically():
    report = profile_csv("d\n2024-02-29\n2023-12-31\n2024-01-15\n")
    col = _col(report, "d")
    assert col["type"] == "iso_date"
    assert col["min"] == "2023-12-31"
    assert col["max"] == "2024-02-29"


def test_invalid_calendar_dates_are_strings():
    report = profile_csv("d\n2024-02-30\n2024-02-28\n2024-02-27\n")
    assert _col(report, "d")["type"] == "iso_date"
    assert report["findings"]["type_drift"] == [
        {
            "line": 2,
            "column": "d",
            "index": 0,
            "value": "2024-02-30",
            "expected_type": "iso_date",
            "actual_type": "string",
        }
    ]


def test_bool_column_bounds():
    report = profile_csv("b\ntrue\nFalse\n")
    col = _col(report, "b")
    assert col["type"] == "bool"
    assert col["min"] is False
    assert col["max"] is True


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        profile_csv("a\n1\n", high_null_threshold=1.5)


def test_malformed_csv_raises_value_error():
    with pytest.raises(ValueError, match="line 2"):
        profile_csv("a\n" + "x" * 200_000 + "\n")


def test_spec_example_one_two_x_three_flags_only_the_x_line():
    report = profile_csv("v\n1\n2\nx\n3\n")
    assert _col(report, "v")["type"] == "int"
    assert [(d["line"], d["value"]) for d in report["findings"]["type_drift"]] == [(4, "x")]
