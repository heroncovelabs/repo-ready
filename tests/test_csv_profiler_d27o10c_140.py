import json

import pytest

from repo_ready.csv_profiler_d27o10c_140 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def test_mixed_types_and_bounds():
    text = "i,f,b,s\n1,1.5,true,x\n2,2,False,y\n-3,,true,x\n"
    report = profile_csv(text)
    assert [c["name"] for c in report["columns"]] == ["i", "f", "b", "s"]
    assert report["row_count"] == 3
    i = _col(report, "i")
    assert (i["type"], i["min"], i["max"], i["distinct_count"]) == ("int", -3, 2, 3)
    f = _col(report, "f")
    assert (f["type"], f["min"], f["max"], f["null_count"]) == ("float", 1.5, 2, 1)
    assert f["null_rate"] == pytest.approx(1 / 3, rel=1e-6)
    b = _col(report, "b")
    assert (b["type"], b["min"], b["max"], b["distinct_count"]) == ("bool", None, None, 2)
    s = _col(report, "s")
    assert (s["type"], s["min"], s["max"], s["distinct_count"]) == ("string", "x", "y", 2)
    assert report["issues"] == []


def test_iso_dates_and_invalid_dates():
    report = profile_csv("d\n2024-01-02\n2023-12-31\n")
    d = _col(report, "d")
    assert d["type"] == "iso_date"
    assert (d["min"], d["max"]) == ("2023-12-31", "2024-01-02")
    invalid = profile_csv("d\n2024-02-30\n2024-01-01\n")
    assert _col(invalid, "d")["type"] == "string"


def test_null_tokens_and_all_null_column():
    report = profile_csv("a,b\n,NULL\n N/A ,nan\n")
    a = _col(report, "a")
    assert (a["null_count"], a["null_rate"], a["type"]) == (2, 1.0, "string")
    assert (a["min"], a["max"], a["distinct_count"]) == (None, None, 0)
    assert report["row_count"] == 2


def test_ragged_rows_report_exact_lines_and_are_excluded():
    text = "a,b\n1,2\n3\n4,5,6\n7,8\n"
    report = profile_csv(text)
    assert report["row_count"] == 2
    assert report["issues"] == [
        {"type": "ragged_row", "line": 3, "expected": 2, "actual": 1},
        {"type": "ragged_row", "line": 4, "expected": 2, "actual": 3},
    ]
    assert _col(report, "a")["max"] == 7


def test_duplicate_headers():
    report = profile_csv("x, x ,y\n1,2,3\n")
    assert report["issues"] == [
        {"type": "duplicate_header", "line": 1, "column": "x", "indices": [0, 1]}
    ]
    assert [c["name"] for c in report["columns"]] == ["x", "x", "y"]


def test_type_drift_reports_line_numbers():
    text = "n\n1\n2\nthree\n4\n"
    report = profile_csv(text)
    assert _col(report, "n")["type"] == "string"
    assert report["issues"] == [
        {
            "type": "type_drift",
            "line": 4,
            "column": "n",
            "expected": "int",
            "actual": "string",
            "value": "three",
        }
    ]


def test_int_float_mix_is_not_drift():
    report = profile_csv("n\n1\n2.5\n")
    assert _col(report, "n")["type"] == "float"
    assert report["issues"] == []


def test_high_null_column():
    report = profile_csv("a,b\n1,\n2,\n3,4\n", null_threshold=0.5)
    assert report["issues"] == [{"type": "high_null", "column": "b", "null_rate": 0.666667}]


def test_high_null_threshold_is_strict():
    report = profile_csv("a,b\n1,\n2,4\n", null_threshold=0.5)
    assert report["issues"] == []


def test_blank_lines_are_ignored_and_line_numbers_stay_physical():
    text = "\na,b\n\n1,x\n1\n"
    report = profile_csv(text)
    assert report["row_count"] == 1
    assert report["issues"] == [{"type": "ragged_row", "line": 5, "expected": 2, "actual": 1}]


def test_quoted_newline_counts_physical_lines():
    text = 'a,b\n"multi\nline",1\nx,y,z\n'
    report = profile_csv(text)
    assert report["issues"] == [{"type": "ragged_row", "line": 4, "expected": 2, "actual": 3}]


def test_empty_inputs():
    empty = {"columns": [], "row_count": 0, "issues": []}
    assert profile_csv("") == empty
    assert profile_csv("\n\n") == empty
    header_only = profile_csv("a,b\n")
    assert header_only["row_count"] == 0
    assert _col(header_only, "a")["null_rate"] == 0.0
    assert header_only["issues"] == []


def test_report_is_json_serializable_and_deterministic():
    text = "z,a,m\n1,2024-01-01,true\n2.5,x,\n"
    first = profile_csv(text)
    assert first == profile_csv(text)
    assert json.loads(json.dumps(first)) == first
    assert [c["name"] for c in first["columns"]] == ["z", "a", "m"]


def test_custom_delimiter():
    report = profile_csv("a;b\n1;2\n", delimiter=";")
    assert _col(report, "b")["type"] == "int"


def test_error_paths():
    with pytest.raises(TypeError):
        profile_csv(b"a,b\n")
    with pytest.raises(ValueError):
        profile_csv("a,b\n", delimiter="")
    with pytest.raises(ValueError):
        profile_csv("a,b\n", delimiter="ab")
    with pytest.raises(ValueError):
        profile_csv("a\n1\n", null_threshold=1.5)
    with pytest.raises(ValueError):
        profile_csv("a\n1\n", null_threshold=-0.1)
    with pytest.raises(ValueError):
        profile_csv("a\n1\n", null_threshold=True)
