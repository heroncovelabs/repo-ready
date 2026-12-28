import json

import pytest

from repo_ready.csv_profiler_d27o10c_140 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def test_mixed_types_and_stats():
    text = "id,price,active,name,joined\n1,2.5,true,alice,2024-01-05\n2,3,false,bob,2023-12-31\n3,,true,alice,2024-02-01\n"
    report = profile_csv(text)
    assert report["row_count"] == 3
    assert report["column_count"] == 5
    assert [c["name"] for c in report["columns"]] == ["id", "price", "active", "name", "joined"]
    assert [c["index"] for c in report["columns"]] == [1, 2, 3, 4, 5]

    ident = _col(report, "id")
    assert ident["type"] == "int"
    assert (ident["min"], ident["max"]) == (1, 3)
    assert ident["distinct_count"] == 3
    assert ident["null_count"] == 0 and ident["null_rate"] == 0.0

    price = _col(report, "price")
    assert price["type"] == "float"
    assert (price["min"], price["max"]) == (2.5, 3.0)
    assert price["null_count"] == 1
    assert price["null_rate"] == pytest.approx(1 / 3, rel=1e-5)

    assert _col(report, "active")["type"] == "bool"
    assert _col(report, "active")["min"] is None
    name = _col(report, "name")
    assert name["type"] == "string"
    assert (name["min"], name["max"]) == ("alice", "bob")
    assert name["distinct_count"] == 2
    joined = _col(report, "joined")
    assert joined["type"] == "iso_date"
    assert (joined["min"], joined["max"]) == ("2023-12-31", "2024-02-01")


def test_numeric_without_float_is_int_and_int_column_with_float_is_float():
    report = profile_csv("a,b\n1,1\n2,2.0\n")
    assert _col(report, "a")["type"] == "int"
    assert _col(report, "b")["type"] == "float"
    assert _col(report, "b")["max"] == 2.0
    assert report["anomalies"]["type_drift"] == []


def test_signs_exponents_and_bool_case():
    report = profile_csv("n,f,b\n-3,+1e3,TRUE\n+4,-.5,False\n")
    assert _col(report, "n")["type"] == "int"
    assert _col(report, "n")["min"] == -3
    assert _col(report, "f")["type"] == "float"
    assert _col(report, "f")["min"] == -0.5
    assert _col(report, "b")["type"] == "bool"


def test_ragged_rows_with_exact_line_numbers():
    text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
    report = profile_csv(text)
    assert report["anomalies"]["ragged_rows"] == [
        {"line": 3, "expected": 3, "actual": 2},
        {"line": 5, "expected": 3, "actual": 4},
    ]
    assert report["row_count"] == 3
    assert _col(report, "c")["null_count"] == 1


def test_ragged_line_numbers_account_for_quoted_multiline_records():
    text = 'a,b\n"x\ny",1\n2\n'
    report = profile_csv(text)
    assert report["anomalies"]["ragged_rows"] == [{"line": 4, "expected": 2, "actual": 1}]


def test_duplicate_headers():
    report = profile_csv("id,name,id\n1,a,2\n")
    assert report["anomalies"]["duplicate_headers"] == [
        {"name": "id", "line": 1, "columns": [1, 3]}
    ]
    assert [c["name"] for c in report["columns"]] == ["id", "name", "id"]


def test_high_null_columns_use_strict_threshold():
    text = "a,b,c\n1,,\n2,,x\n3,,\n4,5,\n"
    report = profile_csv(text)
    names = [entry["name"] for entry in report["anomalies"]["high_null_columns"]]
    assert names == ["b", "c"]
    assert report["anomalies"]["high_null_columns"][0]["null_rate"] == 0.75

    report = profile_csv(text, high_null_threshold=0.74)
    assert [e["name"] for e in report["anomalies"]["high_null_columns"]] == ["b", "c"]
    report = profile_csv(text, high_null_threshold=0.75)
    assert report["anomalies"]["high_null_columns"] == []


def test_type_drift_reports_line_numbers():
    text = "x,y\n1,a\n2,b\nabc,c\n3,2024-01-01\n"
    report = profile_csv(text)
    assert _col(report, "x")["type"] == "string"
    assert report["anomalies"]["type_drift"] == [
        {"line": 4, "column": "x", "expected": "int", "actual": "string", "value": "abc"},
        {"line": 5, "column": "y", "expected": "string", "actual": "iso_date", "value": "2024-01-01"},
    ]


def test_type_drift_in_mixed_float_column_accepts_ints():
    text = "v\n1.5\n2.5\n3\nxyz\n"
    report = profile_csv(text)
    assert _col(report, "v")["type"] == "string"
    assert report["anomalies"]["type_drift"] == [
        {"line": 5, "column": "v", "expected": "float", "actual": "string", "value": "xyz"}
    ]


def test_iso_dates_validation():
    report = profile_csv("d\n2024-02-29\n2023-02-29\n2024-13-01\n2024-1-01\n")
    assert _col(report, "d")["type"] == "string"
    report = profile_csv("d\n2024-02-29\n2023-01-31\n")
    d = _col(report, "d")
    assert d["type"] == "iso_date"
    assert (d["min"], d["max"]) == ("2023-01-31", "2024-02-29")


def test_empty_inputs():
    for text in ["", "\n", "\n\n"]:
        report = profile_csv(text)
        assert report["row_count"] == 0
        assert report["column_count"] == 0
        assert report["columns"] == []
        assert all(v == [] for v in report["anomalies"].values())


def test_header_only_yields_empty_columns():
    report = profile_csv("a,b\n")
    assert report["row_count"] == 0
    col = _col(report, "a")
    assert col["type"] == "string"
    assert col["null_rate"] == 0.0
    assert col["min"] is None and col["max"] is None
    assert col["distinct_count"] == 0


def test_all_null_column_and_whitespace_nulls():
    report = profile_csv("a,b\n  ,x\n,y\n")
    a = _col(report, "a")
    assert a["null_count"] == 2
    assert a["type"] == "string"
    assert a["min"] is None


def test_explicit_delimiter_and_sniffing():
    report = profile_csv("a;b\n1;2\n")
    assert report["dialect"] == {"delimiter": ";"}
    assert _col(report, "b")["type"] == "int"
    report = profile_csv("a|b\n1|2\n", delimiter="|")
    assert report["dialect"] == {"delimiter": "|"}
    assert profile_csv("single\n1\n")["dialect"] == {"delimiter": ","}


def test_report_is_json_serializable_and_deterministic():
    text = "b,a\n2,x\n1,y\n"
    first = profile_csv(text)
    assert json.dumps(first) == json.dumps(profile_csv(text))
    assert json.loads(json.dumps(first)) == first


@pytest.mark.parametrize(
    "text, kwargs, exc",
    [
        (None, {}, TypeError),
        (b"a,b\n", {}, TypeError),
        ("a\n1\n", {"high_null_threshold": 1.5}, ValueError),
        ("a\n1\n", {"high_null_threshold": -0.1}, ValueError),
        ("a\n1\n", {"high_null_threshold": True}, ValueError),
        ("a\n1\n", {"delimiter": ""}, ValueError),
        ("a\n1\n", {"delimiter": ",,"}, ValueError),
    ],
)
def test_invalid_arguments_raise(text, kwargs, exc):
    with pytest.raises(exc):
        profile_csv(text, **kwargs)
