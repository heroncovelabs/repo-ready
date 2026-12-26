import json

import pytest

from repo_ready.csv_profiler_d25o6b_039 import profile_csv

NO_ANOMALIES = {
    "ragged_rows": [],
    "duplicate_headers": [],
    "high_null_columns": [],
    "type_drift": [],
}


def _types(report):
    return [column["type"] for column in report["columns"]]


def test_infers_types_and_bounds_in_column_order():
    text = "z,f,b,d,s\n10,1.5,true,2024-03-01,pear\n9,2,FALSE,2023-12-31,apple\n"
    report = profile_csv(text)

    assert [c["name"] for c in report["columns"]] == ["z", "f", "b", "d", "s"]
    assert _types(report) == ["int", "float", "bool", "iso_date", "string"]
    assert [(c["min"], c["max"]) for c in report["columns"]] == [
        (9, 10),
        (1.5, 2.0),
        (None, None),
        ("2023-12-31", "2024-03-01"),
        ("apple", "pear"),
    ]
    assert report["row_count"] == 2
    assert report["anomalies"] == NO_ANOMALIES
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert profile_csv(text) == report


def test_null_rate_distinct_count_and_high_null_threshold():
    text = "a,b\n1,\n1,\n2,x\n,\n"
    report = profile_csv(text)

    first, second = report["columns"]
    assert (first["null_count"], first["null_rate"], first["distinct_count"]) == (1, 0.25, 2)
    assert (second["null_count"], second["null_rate"], second["distinct_count"]) == (3, 0.75, 1)
    assert report["anomalies"]["high_null_columns"] == [
        {"column_index": 2, "column": "b", "null_rate": 0.75}
    ]
    lowered = profile_csv(text, high_null_threshold=0.25)
    assert [e["column"] for e in lowered["anomalies"]["high_null_columns"]] == ["a", "b"]


def test_mixed_types_report_drift_with_lines():
    report = profile_csv("n,m\n1,a\noops,2\n3,b\n")

    assert _types(report) == ["string", "string"]
    assert report["anomalies"]["type_drift"] == [
        {
            "line": 3,
            "column_index": 1,
            "column": "n",
            "expected": "int",
            "found": "string",
            "value": "oops",
        },
        {
            "line": 3,
            "column_index": 2,
            "column": "m",
            "expected": "string",
            "found": "int",
            "value": "2",
        },
    ]


def test_int_and_float_are_counted_together():
    report = profile_csv("n\n1\n2.5\nx\n")

    drift = report["anomalies"]["type_drift"]
    assert [(e["line"], e["expected"], e["found"]) for e in drift] == [(4, "float", "string")]


def test_drift_tie_goes_to_first_type():
    drift = profile_csv("v\ntrue\n7\n")["anomalies"]["type_drift"]

    assert [(e["line"], e["expected"], e["found"]) for e in drift] == [(3, "bool", "int")]


def test_ragged_rows_have_exact_lines_after_multiline_and_blank_lines():
    text = 'a,b\n"x\ny",1\n\nshort\nz,2,extra\n'
    report = profile_csv(text, delimiter=",")

    assert report["anomalies"]["ragged_rows"] == [
        {"line": 5, "expected": 2, "found": 1},
        {"line": 6, "expected": 2, "found": 3},
    ]
    assert report["row_count"] == 3
    assert report["columns"][1]["null_count"] == 1


def test_duplicate_headers():
    report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")

    assert report["anomalies"]["duplicate_headers"] == [
        {"line": 2, "name": "id", "column_indexes": [1, 3]},
        {"line": 2, "name": "name", "column_indexes": [2, 4]},
    ]
    assert report["column_count"] == 5


@pytest.mark.parametrize("text", ["", "\n\n"])
def test_empty_input(text):
    report = profile_csv(text)

    assert report["row_count"] == 0
    assert report["column_count"] == 0
    assert report["columns"] == []
    assert report["anomalies"] == NO_ANOMALIES


def test_header_only_and_all_null_column():
    column = profile_csv("a\n")["columns"][0]
    assert (column["type"], column["null_rate"], column["min"]) == ("string", 0.0, None)

    report = profile_csv('a\n""\n')
    assert report["columns"][0]["null_rate"] == 1.0
    assert report["columns"][0]["max"] is None


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2024-02-29", "iso_date"),
        ("2023-02-29", "string"),
        ("2024-13-01", "string"),
        ("20240101", "int"),
        ("2024-1-1", "string"),
        ("-3", "int"),
        ("1e3", "float"),
        (".5", "float"),
        ("nan", "string"),
        ("inf", "string"),
        ("1e999", "string"),
        ("9" * 400, "string"),
        ("1_000", "string"),
        (" 1", "string"),
        ("yes", "string"),
    ],
)
def test_value_classification(value, expected):
    assert _types(profile_csv(f"v\n{value}\n")) == [expected]


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_detects_delimiter(delimiter):
    report = profile_csv(f"a{delimiter}b\r\n1{delimiter}2\r\n")

    assert report["dialect"] == {
        "delimiter": delimiter,
        "quotechar": '"',
        "line_terminator": "\r\n",
    }
    assert report["column_count"] == 2


def test_single_column_falls_back_to_comma():
    assert profile_csv("a")["dialect"] == {
        "delimiter": ",",
        "quotechar": '"',
        "line_terminator": None,
    }


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"delimiter": 1}, TypeError),
        ({"delimiter": ""}, ValueError),
        ({"delimiter": ",,"}, ValueError),
        ({"delimiter": '"'}, ValueError),
        ({"delimiter": "\n"}, ValueError),
        ({"high_null_threshold": True}, TypeError),
        ({"high_null_threshold": "0.5"}, TypeError),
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


@pytest.mark.parametrize("delimiter", [None, ","])
@pytest.mark.parametrize("text", ['a,b\n1,"x\n2\n3,4,5\n', 'a,b\n"x"y,1\n'])
def test_malformed_quoting_raises_value_error(text, delimiter):
    with pytest.raises(ValueError, match="line 2"):
        profile_csv(text, delimiter=delimiter)


def test_detects_delimiter_with_quoted_fields():
    report = profile_csv('"a";"b"\n"1";"2"\n')

    assert report["dialect"]["delimiter"] == ";"
    assert [c["name"] for c in report["columns"]] == ["a", "b"]


@pytest.mark.parametrize(
    "value, expected",
    [("0" * 5000 + "1", 1), ("-" + "0" * 5000 + "7", -7), ("+" + "0" * 5000, 0)],
)
def test_long_zero_padded_integers(value, expected):
    column = profile_csv(f"v\n{value}\n")["columns"][0]

    assert (column["type"], column["min"], column["max"]) == ("int", expected, expected)


def test_unparseable_csv_raises_value_error():
    with pytest.raises(ValueError, match="line 2"):
        profile_csv("a\n" + "x" * 200_000 + "\n")
