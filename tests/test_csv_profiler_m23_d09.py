"""Tests for the CSV profiler and anomaly detector."""

import json

import pytest

from repo_ready.csv_profiler_m23_d09 import CSVProfileError, profile_csv

NO_ANOMALIES = {
    "duplicate_headers": [],
    "ragged_rows": [],
    "high_null_columns": [],
    "type_drift": [],
}


def column(text, **kwargs):
    return profile_csv(text, **kwargs)["columns"][0]


def test_infers_every_type_with_bounds():
    report = profile_csv(
        "i,f,b,d,s\n"
        "10,1.5,true,2024-03-01,pear\n"
        "-2,2,FALSE,2023-12-31,apple\n"
        "10,1e1,True,2024-02-29,pear\n"
    )
    summary = [(c["type"], c["distinct_count"], c["min"], c["max"]) for c in report["columns"]]
    assert summary == [
        ("int", 2, -2, 10),
        ("float", 3, 1.5, 10.0),
        ("bool", 3, False, True),
        ("iso_date", 3, "2023-12-31", "2024-03-01"),
        ("string", 2, "apple", "pear"),
    ]
    assert [c["name"] for c in report["columns"]] == ["i", "f", "b", "d", "s"]
    assert [c["column"] for c in report["columns"]] == [1, 2, 3, 4, 5]
    assert report["row_count"] == 3
    assert report["column_count"] == 5
    assert report["anomalies"] == NO_ANOMALIES
    assert report["ok"] is True


@pytest.mark.parametrize(
    "value", ["2023-02-29", "2024-13-01", "2024/01/01", "nan", "inf", "1e999", " 1", "1_000"]
)
def test_lookalikes_are_strings(value):
    assert column(f"a\n{value}\n")["type"] == "string"


def test_compact_date_digits_are_int():
    assert column("a\n20240101\n")["type"] == "int"


def test_overlong_number_is_string():
    assert column("a\n" + "0" * 4301 + "\n")["type"] == "string"


def test_null_rate_and_high_null_lines():
    report = profile_csv("a,b\n1,\n2,x\n3,\n")
    assert report["columns"][1]["null_count"] == 2
    assert report["columns"][1]["null_rate"] == 2 / 3
    assert report["anomalies"]["high_null_columns"] == [
        {"column": 2, "name": "b", "null_rate": 2 / 3, "lines": [2, 4]}
    ]
    assert report["ok"] is False


def test_high_null_threshold_is_inclusive_and_configurable():
    text = "a\n1\n\n"
    assert profile_csv(text)["anomalies"]["high_null_columns"][0]["lines"] == [3]
    assert profile_csv(text, high_null_threshold=0.6)["anomalies"] == NO_ANOMALIES


def test_mixed_types_report_drift_lines():
    report = profile_csv("n,d\n1,2024-01-01\noops,2024-01-02\n3,true\n4,2024-01-04\n")
    assert [c["type"] for c in report["columns"]] == ["string", "string"]
    assert report["anomalies"]["type_drift"] == [
        {
            "column": 1,
            "name": "n",
            "line": 3,
            "value": "oops",
            "expected_type": "int",
            "actual_type": "string",
        },
        {
            "column": 2,
            "name": "d",
            "line": 4,
            "value": "true",
            "expected_type": "iso_date",
            "actual_type": "bool",
        },
    ]


def test_int_and_float_form_one_family():
    report = profile_csv("a\n1\n2.5\nx\n")
    drift = report["anomalies"]["type_drift"]
    assert [(d["line"], d["expected_type"]) for d in drift] == [(4, "float")]


def test_drift_tie_goes_to_first_seen_kind():
    drift = profile_csv("a\nx\n1\n")["anomalies"]["type_drift"]
    assert [(d["line"], d["expected_type"], d["actual_type"]) for d in drift] == [
        (3, "string", "int")
    ]


def test_ragged_rows():
    report = profile_csv("a,b\n1,2\n3\n4,5,6\n\n")
    assert report["anomalies"]["ragged_rows"] == [
        {"line": 3, "expected_fields": 2, "actual_fields": 1},
        {"line": 4, "expected_fields": 2, "actual_fields": 3},
        {"line": 5, "expected_fields": 2, "actual_fields": 0},
    ]
    assert report["columns"][1]["null_count"] == 2
    assert report["columns"][1]["max"] == 5


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_line_numbers_follow_multiline_fields(newline):
    text = newline.join(["a,b", '"x', 'y",1', "z", ""])
    assert profile_csv(text)["anomalies"]["ragged_rows"] == [
        {"line": 4, "expected_fields": 2, "actual_fields": 1}
    ]


def test_duplicate_headers():
    report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
    assert report["anomalies"]["duplicate_headers"] == [
        {"name": "id", "columns": [1, 3, 5], "line": 1},
        {"name": "name", "columns": [2, 4], "line": 1},
    ]
    assert [c["min"] for c in report["columns"]] == [1, "a", 2, "b", 3]


def test_empty_input():
    assert profile_csv("") == {
        "dialect": {"delimiter": ",", "quotechar": '"'},
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": NO_ANOMALIES,
        "ok": True,
    }


def test_header_only():
    report = profile_csv("a,b\n", high_null_threshold=0)
    assert report["row_count"] == 0
    assert report["columns"][0] == {
        "column": 1,
        "name": "a",
        "type": "string",
        "null_count": 0,
        "null_rate": 0.0,
        "distinct_count": 0,
        "min": None,
        "max": None,
    }
    assert report["anomalies"] == NO_ANOMALIES


def test_custom_delimiter():
    report = profile_csv("a;b\n1;2\n", delimiter=";")
    assert report["column_count"] == 2
    assert report["dialect"]["delimiter"] == ";"


def test_report_is_json_serializable_and_deterministic():
    text = "b,a\n1,\nx,2\n3\n"
    first = json.dumps(profile_csv(text), allow_nan=False)
    assert first == json.dumps(profile_csv(text), allow_nan=False)


@pytest.mark.parametrize("text", ['a\n"open\n', 'a\n"x"y\n'])
def test_malformed_csv_raises(text):
    with pytest.raises(CSVProfileError, match="line 2"):
        profile_csv(text)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"delimiter": 1}, TypeError),
        ({"delimiter": ""}, ValueError),
        ({"delimiter": ",,"}, ValueError),
        ({"delimiter": '"'}, ValueError),
        ({"delimiter": "\n"}, ValueError),
        ({"high_null_threshold": True}, TypeError),
        ({"high_null_threshold": "1"}, TypeError),
        ({"high_null_threshold": -0.1}, ValueError),
        ({"high_null_threshold": 1.1}, ValueError),
        ({"high_null_threshold": float("nan")}, ValueError),
    ],
)
def test_invalid_options(kwargs, error):
    with pytest.raises(error):
        profile_csv("a\n1\n", **kwargs)


def test_non_string_text_raises():
    with pytest.raises(TypeError):
        profile_csv(b"a\n1\n")
