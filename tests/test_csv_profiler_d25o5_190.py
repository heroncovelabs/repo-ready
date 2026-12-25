import json

import pytest

from repo_ready.csv_profiler_d25o5_190 import profile_csv


def _column(name, position, kind, nulls, rate, distinct, low, high):
    return {
        "name": name,
        "position": position,
        "type": kind,
        "null_count": nulls,
        "null_rate": rate,
        "distinct_count": distinct,
        "min": low,
        "max": high,
    }


def test_infers_types_bounds_and_distinct_counts():
    text = (
        "i,f,b,d,s\n"
        "2,1,true,2024-03-01,pear\n"
        "-5,2.5,FALSE,2023-12-31,apple\n"
        "2,,true,2024-02-29,pear\n"
    )
    report = profile_csv(text)

    assert report["row_count"] == 3
    assert report["columns"] == [
        _column("i", 1, "int", 0, 0.0, 2, -5, 2),
        _column("f", 2, "float", 1, 0.333333, 2, 1.0, 2.5),
        _column("b", 3, "bool", 0, 0.0, 2, False, True),
        _column("d", 4, "iso_date", 0, 0.0, 3, "2023-12-31", "2024-03-01"),
        _column("s", 5, "string", 0, 0.0, 2, "apple", "pear"),
    ]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert profile_csv(text) == report


def test_type_drift_reports_exact_lines_in_line_then_column_order():
    text = "n,d\n1,2024-01-01\n2,2023-02-29\nx,2024-01-03\n4,2024-01-04\n"
    report = profile_csv(text)

    assert report["anomalies"]["type_drift"] == [
        {
            "line": 3,
            "column": "d",
            "position": 2,
            "expected": "iso_date",
            "found": "string",
            "value": "2023-02-29",
        },
        {
            "line": 4,
            "column": "n",
            "position": 1,
            "expected": "int",
            "found": "string",
            "value": "x",
        },
    ]
    assert report["columns"][0] == _column("n", 1, "int", 0, 0.0, 4, 1, 4)


def test_mixed_types_without_majority_are_strings():
    report = profile_csv("m\n1\nabc\n")

    assert report["columns"][0]["type"] == "string"
    assert report["anomalies"]["type_drift"] == []


@pytest.mark.parametrize("value", ["nan", "inf", "1e999", " 1", "1_000", "2024/01/01"])
def test_non_finite_and_loose_forms_are_strings(value):
    assert profile_csv(f"v\n{value}\n")["columns"][0]["type"] == "string"


def test_ragged_rows_use_physical_lines_and_skip_statistics():
    text = 'a,b\r\n"x\r\ny",1\r\n3\r\n\r\n4,5,6\r\n'
    report = profile_csv(text)

    assert report["row_count"] == 4
    assert report["anomalies"]["ragged_rows"] == [
        {"line": 4, "expected_fields": 2, "actual_fields": 1},
        {"line": 5, "expected_fields": 2, "actual_fields": 0},
        {"line": 6, "expected_fields": 2, "actual_fields": 3},
    ]
    assert report["columns"][1] == _column("b", 2, "int", 0, 0.0, 1, 1, 1)


def test_duplicate_headers():
    report = profile_csv("id,x,id,x,y\n1,2,3,4,5\n")

    assert report["anomalies"]["duplicate_headers"] == [
        {"name": "id", "positions": [1, 3], "line": 1},
        {"name": "x", "positions": [2, 4], "line": 1},
    ]
    assert [c["name"] for c in report["columns"]] == ["id", "x", "id", "x", "y"]


def test_high_null_columns_use_strict_threshold():
    text = "a,b\n,1\n,\n3,2\n"

    assert profile_csv(text)["anomalies"]["high_null_columns"] == [
        {"name": "a", "position": 1, "null_rate": 0.666667, "lines": [2, 3]}
    ]
    assert profile_csv("a,b\n,1\n2,3\n")["anomalies"]["high_null_columns"] == []


def test_blank_line_is_null_in_single_column_file():
    report = profile_csv("a\n1\n\n2\n")

    assert report["anomalies"]["ragged_rows"] == []
    assert report["columns"][0]["null_count"] == 1


def test_empty_input():
    assert profile_csv("") == {
        "dialect": {"delimiter": ",", "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }


def test_header_only_input():
    report = profile_csv("a,b\n")

    assert report["row_count"] == 0
    assert report["columns"][0] == _column("a", 1, "string", 0, 0.0, 0, None, None)


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_detects_delimiter(delimiter):
    report = profile_csv(f"a{delimiter}b\n1{delimiter}2\n")

    assert report["dialect"]["delimiter"] == delimiter
    assert len(report["columns"]) == 2


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_detection_skips_candidates_that_cannot_parse(delimiter):
    # Under any other delimiter each line is one field above csv's size limit.
    line = delimiter.join(["1"] * 70_000)
    report = profile_csv(f"{line}\n{line}\n")

    assert report["dialect"]["delimiter"] == delimiter
    assert len(report["columns"]) == 70_000
    assert report["columns"][-1]["type"] == "int"


def test_explicit_delimiter():
    report = profile_csv("a:b\n1:2\n", delimiter=":")

    assert [c["name"] for c in report["columns"]] == ["a", "b"]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"delimiter": ""}, ValueError),
        ({"delimiter": ",,"}, ValueError),
        ({"delimiter": '"'}, ValueError),
        ({"delimiter": "\n"}, ValueError),
        ({"delimiter": 1}, TypeError),
        ({"null_threshold": -0.1}, ValueError),
        ({"null_threshold": 1.1}, ValueError),
        ({"null_threshold": float("nan")}, ValueError),
        ({"null_threshold": True}, TypeError),
        ({"null_threshold": "0.5"}, TypeError),
    ],
)
def test_invalid_options(kwargs, error):
    with pytest.raises(error):
        profile_csv("a\n1\n", **kwargs)


def test_non_string_text():
    with pytest.raises(TypeError):
        profile_csv(b"a\n1\n")


def test_oversized_field_raises_value_error():
    with pytest.raises(ValueError, match="malformed CSV"):
        profile_csv("a\n" + "x" * 200_000 + "\n")
