"""Tests for the CSV dialect/schema profiler."""

import csv
import json

import pytest

from repo_ready.csv_profiler_d25o2_063 import CsvProfileError, profile_csv


def _column(report, index):
    return report["columns"][index - 1]


def test_infers_types_bounds_and_counts():
    text = (
        "i,f,b,d,s\n"
        "10,1,true,2024-02-29,pear\n"
        "-2,2.5,FALSE,2023-12-31,apple\n"
        "10,1e2,True,2024-01-01,apple\n"
    )
    report = profile_csv(text)
    summary = [(c["name"], c["type"], c["min"], c["max"], c["distinct_count"]) for c in report["columns"]]
    assert summary == [
        ("i", "int", -2, 10, 2),
        ("f", "float", 1.0, 100.0, 3),
        ("b", "bool", False, True, 3),
        ("d", "iso_date", "2023-12-31", "2024-02-29", 3),
        ("s", "string", "apple", "pear", 2),
    ]
    assert report["row_count"] == 3
    assert report["type_drift"] == []


@pytest.mark.parametrize("value", ["2023-02-29", "2024-13-01", "2024-W01-1", "nan", "inf", "1e999", " 1", "1_000"])
def test_non_conforming_values_are_strings(value):
    assert _column(profile_csv(f"a\n{value}\n"), 1)["type"] == "string"


def test_compact_digits_are_an_int_not_a_date():
    assert _column(profile_csv("a\n20240101\n"), 1)["type"] == "int"


def test_oversized_int_is_a_string():
    assert _column(profile_csv("a\n" + "9" * 5000 + "\n"), 1)["type"] == "string"


def test_null_rates_and_high_null_columns():
    report = profile_csv("a,b,c\n1,,\n2,x,\n")
    assert [c["null_rate"] for c in report["columns"]] == [0.0, 0.5, 1.0]
    assert [c["null_count"] for c in report["columns"]] == [0, 1, 2]
    assert report["high_null_columns"] == [
        {"index": 2, "name": "b", "null_rate": 0.5},
        {"index": 3, "name": "c", "null_rate": 1.0},
    ]
    empty = _column(report, 3)
    assert (empty["type"], empty["min"], empty["max"], empty["distinct_count"]) == ("string", None, None, 0)


def test_high_null_threshold_is_configurable():
    report = profile_csv("a,b\n1,\n2,x\n", high_null_threshold=0.75)
    assert report["high_null_columns"] == []


def test_mixed_types_report_drift_lines_in_column_order():
    text = "n,d\n1,2024-01-01\n2,oops\nabc,2024-01-03\n3.5,2024-01-04\n"
    report = profile_csv(text)
    assert [c["type"] for c in report["columns"]] == ["string", "string"]
    assert report["type_drift"] == [
        {
            "line": 4,
            "column": "n",
            "column_index": 1,
            "expected_type": "float",
            "actual_type": "string",
            "value": "abc",
        },
        {
            "line": 3,
            "column": "d",
            "column_index": 2,
            "expected_type": "iso_date",
            "actual_type": "string",
            "value": "oops",
        },
    ]


def test_drift_tie_goes_to_first_seen_kind():
    drift = profile_csv("a\n1\ntrue\n")["type_drift"]
    assert [(d["line"], d["expected_type"], d["actual_type"]) for d in drift] == [(3, "int", "bool")]
    assert profile_csv("a\nx\n1\n")["type_drift"] == []


def test_ragged_rows_have_exact_lines_after_multiline_and_blank_lines():
    text = 'a,b\r\n"x\r\ny",1\r\n\r\nonly\r\n1,2,3\r\n'
    report = profile_csv(text)
    assert report["ragged_rows"] == [
        {"line": 5, "expected": 2, "actual": 1},
        {"line": 6, "expected": 2, "actual": 3},
    ]
    assert report["row_count"] == 3
    assert _column(report, 2)["null_count"] == 1


def test_duplicate_headers():
    report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
    assert report["duplicate_headers"] == [
        {"name": "id", "line": 2, "columns": [1, 3, 5]},
        {"name": "name", "line": 2, "columns": [2, 4]},
    ]
    assert [c["index"] for c in report["columns"]] == [1, 2, 3, 4, 5]


def test_single_column_blank_line_is_null():
    report = profile_csv("a\n1\n\n2\n")
    assert report["row_count"] == 3
    assert _column(report, 1)["null_count"] == 1


@pytest.mark.parametrize("text", ["", "\n\n"])
def test_empty_input(text):
    assert profile_csv(text) == {
        "dialect": {"delimiter": ",", "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }


def test_header_only():
    report = profile_csv("a,b\n", high_null_threshold=0)
    assert report["row_count"] == 0
    assert [(c["type"], c["null_rate"]) for c in report["columns"]] == [("string", 0.0)] * 2
    assert report["high_null_columns"] == []


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_detects_delimiter(delimiter):
    text = delimiter.join(["a", "b"]) + "\n" + delimiter.join(["1", "2"]) + "\n"
    report = profile_csv(text)
    assert report["dialect"]["delimiter"] == delimiter
    assert [c["name"] for c in report["columns"]] == ["a", "b"]


def test_explicit_delimiter():
    assert [c["name"] for c in profile_csv("a:b\n1:2\n", delimiter=":")["columns"]] == ["a", "b"]


def test_report_is_deterministic_and_json_serializable():
    text = "a,b\n1,2024-01-01\n,x\n"
    report = profile_csv(text)
    assert report == profile_csv(text)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"delimiter": ""}, ValueError),
        ({"delimiter": ",,"}, ValueError),
        ({"delimiter": '"'}, ValueError),
        ({"delimiter": "\n"}, ValueError),
        ({"delimiter": 1}, TypeError),
        ({"high_null_threshold": True}, TypeError),
        ({"high_null_threshold": "0.5"}, TypeError),
        ({"high_null_threshold": 1.5}, ValueError),
        ({"high_null_threshold": -0.1}, ValueError),
    ],
)
def test_invalid_arguments(kwargs, error):
    with pytest.raises(error):
        profile_csv("a\n1\n", **kwargs)


def test_non_str_text():
    with pytest.raises(TypeError):
        profile_csv(b"a\n1\n")


def test_csv_parse_error():
    with pytest.raises(CsvProfileError, match="line 2"):
        profile_csv("a\n" + "x" * (csv.field_size_limit() + 1) + "\n")
