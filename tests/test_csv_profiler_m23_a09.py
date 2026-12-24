"""Tests for the CSV profiler."""

import json

import pytest

from repo_ready.csv_profiler_m23_a09 import profile_csv


def _column(text, **kwargs):
    return profile_csv(text, **kwargs)["columns"][0]


@pytest.mark.parametrize(
    ("values", "kind", "low", "high"),
    [
        (["10", "-2", "+3"], "int", -2, 10),
        (["1.5", "2", "1e1"], "float", 1.5, 10.0),
        (["TRUE", "false"], "bool", False, True),
        (["2024-02-29", "2023-12-31"], "iso_date", "2023-12-31", "2024-02-29"),
        (["pear", "apple"], "string", "apple", "pear"),
        (["2023-02-29"], "string", "2023-02-29", "2023-02-29"),
        (["nan"], "string", "nan", "nan"),
        (["1e999"], "string", "1e999", "1e999"),
        ([" 1"], "string", " 1", " 1"),
    ],
)
def test_type_inference_and_bounds(values, kind, low, high):
    column = _column("v\n" + "\n".join(values) + "\n")
    assert (column["type"], column["min"], column["max"]) == (kind, low, high)


def test_oversized_integer_is_a_string():
    assert _column("v\n" + "9" * 309 + "\n")["type"] == "string"


def test_null_rate_and_distinct_count():
    column = _column("a,b\n1,x\n,x\n1,x\n")
    assert column["null_count"] == 1
    assert column["null_rate"] == 0.333333
    assert column["distinct_count"] == 1


def test_mixed_types_report_drift_with_lines():
    report = profile_csv("n,d\n1,2024-01-01\nx,2024-01-02\n3,soon\n4,2024-01-04\n")
    assert [c["type"] for c in report["columns"]] == ["string", "string"]
    assert [c["dominant_type"] for c in report["columns"]] == ["int", "iso_date"]
    assert report["anomalies"]["type_drift_rows"] == [
        {
            "line": 3,
            "position": 1,
            "name": "n",
            "expected_type": "int",
            "actual_type": "string",
            "value": "x",
        },
        {
            "line": 4,
            "position": 2,
            "name": "d",
            "expected_type": "iso_date",
            "actual_type": "string",
            "value": "soon",
        },
    ]


def test_dominant_tie_goes_to_first_seen():
    drift = profile_csv("v\ntrue\n7\n")["anomalies"]["type_drift_rows"]
    assert [(d["line"], d["expected_type"]) for d in drift] == [(3, "bool")]


def test_ragged_rows_use_physical_start_lines():
    text = 'a,b\r\n"one\r\ntwo",2\r\n3\r\n\r\n4,5,6\r\n'
    report = profile_csv(text)
    assert report["row_count"] == 4
    assert report["anomalies"]["ragged_rows"] == [
        {"line": 4, "expected_fields": 2, "field_count": 1},
        {"line": 5, "expected_fields": 2, "field_count": 0},
        {"line": 6, "expected_fields": 2, "field_count": 3},
    ]


def test_duplicate_headers():
    report = profile_csv("id,name,id,name,id\n")
    assert report["anomalies"]["duplicate_headers"] == [
        {"line": 1, "name": "id", "positions": [1, 3, 5]},
        {"line": 1, "name": "name", "positions": [2, 4]},
    ]
    assert [c["name"] for c in report["columns"]] == ["id", "name", "id", "name", "id"]


def test_high_null_columns_and_threshold():
    text = "a,b\n1,\n2,3\n"
    assert profile_csv(text)["anomalies"]["high_null_columns"] == [
        {"position": 2, "name": "b", "null_rate": 0.5, "lines": [2]}
    ]
    assert profile_csv(text, high_null_threshold=0.6)["anomalies"]["high_null_columns"] == []


@pytest.mark.parametrize(("text", "width"), [("", 0), ("a,b\n", 2)])
def test_empty_inputs(text, width):
    report = profile_csv(text)
    assert report["row_count"] == 0
    assert report["column_count"] == width
    assert all(not found for found in report["anomalies"].values())
    for column in report["columns"]:
        assert (column["type"], column["dominant_type"]) == ("string", None)
        assert (column["null_rate"], column["min"], column["max"]) == (0.0, None, None)


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiter_detection(delimiter):
    report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")
    assert report["dialect"] == {"delimiter": delimiter, "quotechar": '"'}
    assert report["column_count"] == 2


def test_explicit_delimiter():
    assert profile_csv("a;b\n", delimiter=",")["column_count"] == 1


def test_report_is_deterministic_json():
    text = "a,b\n1,true\n2.5,\n"
    report = profile_csv(text)
    assert report == profile_csv(text)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"text": b"a\n"}, TypeError),
        ({"text": "a", "delimiter": 1}, TypeError),
        ({"text": "a", "delimiter": ""}, ValueError),
        ({"text": "a", "delimiter": '"'}, ValueError),
        ({"text": "a", "high_null_threshold": True}, TypeError),
        ({"text": "a", "high_null_threshold": 1.1}, ValueError),
        ({"text": "a", "high_null_threshold": float("nan")}, ValueError),
        ({"text": "a\n" + "x" * 200_000}, ValueError),
    ],
)
def test_invalid_arguments(kwargs, error):
    with pytest.raises(error):
        profile_csv(**kwargs)
