import csv
import json

import pytest

from repo_ready.csv_profiler_d27o9a_027 import profile_csv

MIXED = (
    "id,name,price,active,joined,note\n"
    "1,Ann,1.5,true,2024-01-02,x\n"
    "2,Bob,2,false,2024-02-03,\n"
    "3,,3.25,true,2024-03-04,y\n"
)


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def test_mixed_types_nulls_distinct_and_bounds():
    report = profile_csv(MIXED, delimiter=",")
    assert report["row_count"] == 3
    assert report["dialect"] == {"delimiter": ",", "quotechar": '"'}
    assert [c["name"] for c in report["columns"]] == [
        "id", "name", "price", "active", "joined", "note",
    ]
    assert [c["index"] for c in report["columns"]] == [0, 1, 2, 3, 4, 5]

    the_id = _col(report, "id")
    assert the_id["type"] == "int"
    assert (the_id["min"], the_id["max"]) == (1, 3)
    assert the_id["null_count"] == 0 and the_id["null_rate"] == 0.0
    assert the_id["distinct_count"] == 3

    name = _col(report, "name")
    assert name["type"] == "string"
    assert name["null_count"] == 1
    assert name["null_rate"] == round(1 / 3, 6)
    assert name["distinct_count"] == 2
    assert (name["min"], name["max"]) == ("Ann", "Bob")

    price = _col(report, "price")
    assert price["type"] == "float"
    assert (price["min"], price["max"]) == (1.5, 3.25)

    active = _col(report, "active")
    assert active["type"] == "bool"
    assert (active["min"], active["max"]) == (None, None)

    note = _col(report, "note")
    assert note["type"] == "string"
    assert note["null_count"] == 1
    assert report["anomalies"] == []


def test_int_and_float_mix_is_float():
    report = profile_csv("v\n1\n2.5\n-3\n", delimiter=",")
    col = _col(report, "v")
    assert col["type"] == "float"
    assert (col["min"], col["max"]) == (-3.0, 2.5)
    assert report["anomalies"] == []


def test_iso_dates_are_typed_and_bounded():
    report = profile_csv("d\n2024-02-29\n2023-12-31\n", delimiter=",")
    col = _col(report, "d")
    assert col["type"] == "iso_date"
    assert (col["min"], col["max"]) == ("2023-12-31", "2024-02-29")


def test_invalid_iso_date_is_string():
    report = profile_csv("d\n2024-02-30\n2024-01-01\n", delimiter=",")
    assert _col(report, "d")["type"] == "string"


def test_numeric_like_words_are_not_inferred():
    report = profile_csv("a,b\nnan,inf\n1e400,True\n", delimiter=",")
    assert _col(report, "a")["type"] == "string"
    assert _col(report, "b")["type"] == "string"


def test_ragged_rows_report_exact_lines():
    text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n\n10,11,12\n"
    report = profile_csv(text, delimiter=",")
    ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
    assert ragged == [
        {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
        {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
    ]
    assert report["row_count"] == 4
    assert _col(report, "c")["null_count"] == 1


def test_quoted_multiline_field_keeps_physical_line_numbers():
    text = 'a,b\n"x\ny",1\n2\n'
    report = profile_csv(text, delimiter=",")
    ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
    assert ragged == [{"kind": "ragged_row", "line": 4, "expected": 2, "actual": 1}]


def test_duplicate_headers_are_reported_on_header_line():
    report = profile_csv("\nx,y,x,x\n1,2,3,4\n", delimiter=",")
    dupes = [a for a in report["anomalies"] if a["kind"] == "duplicate_header"]
    assert dupes == [
        {"kind": "duplicate_header", "line": 2, "column": "x"},
        {"kind": "duplicate_header", "line": 2, "column": "x"},
    ]
    assert [c["name"] for c in report["columns"]] == ["x", "y", "x", "x"]


def test_high_null_column_flagged_with_header_line():
    report = profile_csv("a,b\n1,\n2,\n3,z\n", delimiter=",")
    assert [a for a in report["anomalies"] if a["kind"] == "high_null"] == [
        {"kind": "high_null", "line": 1, "column": "b", "null_rate": round(2 / 3, 6)}
    ]
    report = profile_csv("a,b\n1,\n2,\n3,z\n", delimiter=",", high_null_threshold=0.7)
    assert [a for a in report["anomalies"] if a["kind"] == "high_null"] == []


def test_type_drift_rows_have_exact_lines():
    text = "n,d\n1,2024-01-01\nabc,2024-01-02\n3,2024-01-03\n4,oops\n"
    report = profile_csv(text, delimiter=",")
    drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
    assert drift == [
        {
            "kind": "type_drift", "line": 3, "column": "n",
            "expected": "int", "actual": "string", "value": "abc",
        },
        {
            "kind": "type_drift", "line": 5, "column": "d",
            "expected": "iso_date", "actual": "string", "value": "oops",
        },
    ]
    assert _col(report, "n")["type"] == "string"


def test_anomalies_are_sorted_by_line():
    text = "a,a\n1,2,3\n"
    report = profile_csv(text, delimiter=",")
    lines = [a["line"] for a in report["anomalies"]]
    assert lines == sorted(lines)


def test_empty_inputs():
    for text in ("", "\n\n", "\r\n"):
        report = profile_csv(text)
        assert report["row_count"] == 0
        assert report["columns"] == []
        assert report["anomalies"] == []


def test_header_only_has_zero_rows_and_zero_null_rates():
    report = profile_csv("a,b\n", delimiter=",")
    assert report["row_count"] == 0
    assert [c["null_rate"] for c in report["columns"]] == [0.0, 0.0]
    assert [c["type"] for c in report["columns"]] == ["string", "string"]
    assert report["anomalies"] == []


def test_all_null_column():
    report = profile_csv("a,b\n1,\n2,\n", delimiter=",")
    col = _col(report, "b")
    assert col["null_count"] == 2
    assert col["null_rate"] == 1.0
    assert col["type"] == "string"
    assert (col["min"], col["max"]) == (None, None)
    assert col["distinct_count"] == 0


def test_sniffed_semicolon_dialect():
    report = profile_csv("a;b\n1;2\n3;4\n")
    assert report["dialect"]["delimiter"] == ";"
    assert _col(report, "a")["type"] == "int"


def test_sniff_failure_falls_back_to_comma():
    report = profile_csv("solo\n1\n2\n")
    assert report["dialect"]["delimiter"] == ","
    assert _col(report, "solo")["type"] == "int"


def test_output_is_json_serializable_and_deterministic():
    first = profile_csv(MIXED, delimiter=",")
    second = profile_csv(MIXED, delimiter=",")
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_quoted_cells_and_whitespace_are_handled():
    report = profile_csv('a,b\n" 1 ",x\n2,"y, z"\n', delimiter=",")
    assert _col(report, "a")["type"] == "int"
    assert _col(report, "a")["max"] == 2
    assert _col(report, "b")["distinct_count"] == 2


def test_text_must_be_str():
    with pytest.raises(TypeError):
        profile_csv(b"a,b\n1,2\n")


def test_invalid_threshold_raises():
    for bad in (-0.1, 1.5, True, "0.5"):
        with pytest.raises(ValueError):
            profile_csv("a\n1\n", delimiter=",", high_null_threshold=bad)


def test_invalid_delimiter_raises():
    with pytest.raises(ValueError):
        profile_csv("a,b\n", delimiter=",,")
    with pytest.raises(ValueError):
        profile_csv("a,b\n", delimiter="")


def test_malformed_csv_error_is_wrapped_with_line():
    big = "x" * (csv.field_size_limit() + 1)
    with pytest.raises(ValueError, match="line 2"):
        profile_csv(f"a\n{big}\n", delimiter=",")
