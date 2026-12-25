"""Tests for the CSV profiler and anomaly detector."""

import json

import pytest

from repo_ready.csv_profiler_d25o3_015 import profile_csv


def _column(report, index):
    return report["columns"][index]


def test_infers_types_bounds_and_distinct_counts():
    text = (
        "i,f,b,d,s\n"
        "10,1,true,2024-02-29,pear\n"
        "-2,2.5,FALSE,2023-12-31,apple\n"
        "10,1e1,True,2024-01-01,pear\n"
    )
    report = profile_csv(text)
    summary = [
        (c["name"], c["type"], c["min"], c["max"], c["distinct_count"]) for c in report["columns"]
    ]
    assert summary == [
        ("i", "int", -2, 10, 2),
        ("f", "float", 1.0, 10.0, 3),
        ("b", "bool", False, True, 3),
        ("d", "iso_date", "2023-12-31", "2024-02-29", 3),
        ("s", "string", "apple", "pear", 2),
    ]
    assert [c["index"] for c in report["columns"]] == [1, 2, 3, 4, 5]
    assert report["row_count"] == 3
    assert report["anomalies"]["type_drift"] == []


@pytest.mark.parametrize("value", ["2023-02-29", "2024-13-01", "20240101", "2024-1-1"])
def test_invalid_or_non_extended_dates_are_not_iso_dates(value):
    assert _column(profile_csv(f"d\n{value}\n"), 0)["type"] != "iso_date"


@pytest.mark.parametrize("value", ["nan", "inf", "1e999", " 1", "1_000", "yes"])
def test_non_standard_values_are_strings(value):
    assert _column(profile_csv(f"v\n{value}\n"), 0)["type"] == "string"


def test_mixed_types_report_drift_by_line_then_column():
    text = "n,d\n1,2024-01-01\n2,soon\nx,2024-01-03\n4,2024-01-04\n2.5,7\n"
    report = profile_csv(text)
    assert _column(report, 0)["type"] == "float"
    assert (_column(report, 0)["min"], _column(report, 0)["max"]) == (1.0, 4.0)
    assert _column(report, 1)["type"] == "iso_date"
    drift = report["anomalies"]["type_drift"]
    assert [(d["line"], d["column"], d["actual_type"], d["value"]) for d in drift] == [
        (3, 2, "string", "soon"),
        (4, 1, "string", "x"),
        (6, 2, "int", "7"),
    ]
    assert drift[0]["expected_type"] == "iso_date"
    assert drift[0]["name"] == "d"


def test_no_majority_is_string_without_drift():
    report = profile_csv("v\n1\nabc\n")
    assert _column(report, 0)["type"] == "string"
    assert report["anomalies"]["type_drift"] == []


def test_ragged_rows_have_exact_lines_after_blank_and_multiline_records():
    text = 'a,b\n"x\ny",1\n\n2\n3,4,5\n'
    report = profile_csv(text)
    assert report["anomalies"]["ragged_rows"] == [
        {"line": 5, "expected": 2, "actual": 1},
        {"line": 6, "expected": 2, "actual": 3},
    ]
    assert report["row_count"] == 3
    assert _column(report, 1)["null_count"] == 1


def test_crlf_line_numbers():
    report = profile_csv("a,b\r\n1,2\r\n3\r\n")
    assert report["anomalies"]["ragged_rows"] == [{"line": 3, "expected": 2, "actual": 1}]


def test_duplicate_headers():
    report = profile_csv("\nid,x,id,x,y\n1,2,3,4,5\n")
    assert report["header_line"] == 2
    assert report["anomalies"]["duplicate_headers"] == [
        {"line": 2, "name": "id", "columns": [1, 3]},
        {"line": 2, "name": "x", "columns": [2, 4]},
    ]
    assert [c["name"] for c in report["columns"]] == ["id", "x", "id", "x", "y"]


def test_null_rates_and_high_null_threshold():
    text = "a,b,c\n1,,\n2,5,\n3,,\n"
    report = profile_csv(text)
    assert [c["null_rate"] for c in report["columns"]] == [0.0, 0.666667, 1.0]
    assert [h["column"] for h in report["anomalies"]["high_null_columns"]] == [2, 3]
    assert _column(report, 2) == {
        "index": 3,
        "name": "c",
        "type": "string",
        "null_count": 3,
        "null_rate": 1.0,
        "distinct_count": 0,
        "min": None,
        "max": None,
    }
    strict = profile_csv(text, high_null_threshold=1)
    assert [h["name"] for h in strict["anomalies"]["high_null_columns"]] == ["c"]


@pytest.mark.parametrize("text", ["", "\n\n"])
def test_empty_input(text):
    assert profile_csv(text) == {
        "dialect": {"delimiter": ",", "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }


def test_header_only():
    report = profile_csv("a,b\n", high_null_threshold=0)
    assert report["row_count"] == 0
    assert [c["null_rate"] for c in report["columns"]] == [0.0, 0.0]
    assert report["anomalies"]["high_null_columns"] == []


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_detects_delimiter(delimiter):
    report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
    assert report["dialect"]["delimiter"] == delimiter
    assert len(report["columns"]) == 2


def test_explicit_delimiter():
    report = profile_csv("a:b\n1:2\n", delimiter=":")
    assert [c["type"] for c in report["columns"]] == ["int", "int"]


def test_report_is_deterministic_and_json_serializable():
    text = "a,b\n1,true\n,2024-01-01\n"
    first = json.dumps(profile_csv(text), allow_nan=False)
    assert first == json.dumps(profile_csv(text), allow_nan=False)


@pytest.mark.parametrize(
    ("args", "kwargs", "error"),
    [
        ((b"a\n",), {}, TypeError),
        (("a\n",), {"delimiter": 1}, TypeError),
        (("a\n",), {"delimiter": ""}, ValueError),
        (("a\n",), {"delimiter": ",,"}, ValueError),
        (("a\n",), {"delimiter": '"'}, ValueError),
        (("a\n",), {"high_null_threshold": True}, TypeError),
        (("a\n",), {"high_null_threshold": "0.5"}, TypeError),
        (("a\n",), {"high_null_threshold": 1.1}, ValueError),
        (("a\n",), {"high_null_threshold": float("nan")}, ValueError),
    ],
)
def test_invalid_arguments(args, kwargs, error):
    with pytest.raises(error):
        profile_csv(*args, **kwargs)


def test_oversized_field_raises_value_error():
    with pytest.raises(ValueError, match="line 2"):
        profile_csv("a\n" + "x" * 200_000 + "\n")
