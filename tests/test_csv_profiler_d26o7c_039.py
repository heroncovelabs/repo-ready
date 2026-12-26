import csv
import json

import pytest

from repo_ready.csv_profiler_d26o7c_039 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def test_mixed_types_and_stats():
    text = "id,price,active,name\n1,1.5,true,ann\n2,2,false,bob\n3,,TRUE,ann\n"
    report = profile_csv(text)
    assert report["row_count"] == 3
    assert report["dialect"] == {"delimiter": ",", "quotechar": '"'}
    assert [c["name"] for c in report["columns"]] == ["id", "price", "active", "name"]
    assert [c["index"] for c in report["columns"]] == [0, 1, 2, 3]

    cid = _col(report, "id")
    assert cid["type"] == "int"
    assert (cid["min"], cid["max"], cid["distinct_count"]) == (1, 3, 3)
    assert cid["null_count"] == 0 and cid["null_rate"] == 0.0

    price = _col(report, "price")
    assert price["type"] == "float"
    assert (price["min"], price["max"]) == (1.5, 2.0)
    assert price["null_count"] == 1
    assert price["null_rate"] == pytest.approx(1 / 3)
    assert price["distinct_count"] == 2

    active = _col(report, "active")
    assert active["type"] == "bool"
    assert (active["min"], active["max"]) == (False, True)

    name = _col(report, "name")
    assert name["type"] == "string"
    assert (name["min"], name["max"], name["distinct_count"]) == ("ann", "bob", 2)
    assert report["issues"] == {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift_rows": [],
    }


def test_iso_dates_and_invalid_dates():
    text = "when\n2024-01-05\n2023-12-31\n"
    report = profile_csv(text)
    col = _col(report, "when")
    assert col["type"] == "iso_date"
    assert (col["min"], col["max"]) == ("2023-12-31", "2024-01-05")

    invalid = profile_csv("when\n2024-02-30\n2024-01-01\n")
    assert _col(invalid, "when")["type"] == "string"


def test_numbers_that_are_not_plain_ints_or_floats():
    report = profile_csv("v\n1e400\nnan\n1_000\n")
    assert _col(report, "v")["type"] == "string"


def test_ragged_rows_have_exact_line_numbers():
    text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
    report = profile_csv(text)
    assert report["issues"]["ragged_rows"] == [
        {"line": 3, "expected": 3, "actual": 2},
        {"line": 4, "expected": 3, "actual": 4},
    ]
    # Missing cells count as nulls for their column.
    assert _col(report, "c")["null_count"] == 1


def test_blank_lines_are_skipped_but_counted_in_line_numbers():
    text = "a,b\n\n1,2\n3\n"
    report = profile_csv(text)
    assert report["row_count"] == 2
    assert report["issues"]["ragged_rows"] == [{"line": 4, "expected": 2, "actual": 1}]


def test_quoted_multiline_record_reports_start_line():
    text = 'a,b\n"x\ny",1\n3\n'
    report = profile_csv(text)
    assert report["issues"]["ragged_rows"] == [{"line": 4, "expected": 2, "actual": 1}]


def test_duplicate_headers():
    report = profile_csv("a,b,a,c,b\n1,2,3,4,5\n")
    assert report["issues"]["duplicate_headers"] == [
        {"name": "a", "columns": [1, 3]},
        {"name": "b", "columns": [2, 5]},
    ]
    assert [c["name"] for c in report["columns"]] == ["a", "b", "a", "c", "b"]


def test_high_null_columns_use_threshold():
    text = "x,y\n1,\n2,\n3,5\n4,\n"
    report = profile_csv(text)
    assert report["issues"]["high_null_columns"] == [{"column": "y", "null_rate": 0.75}]
    relaxed = profile_csv(text, high_null_threshold=0.8)
    assert relaxed["issues"]["high_null_columns"] == []


def test_high_null_threshold_zero_ignores_fully_populated_columns():
    report = profile_csv("x\n1\n2\n", high_null_threshold=0)
    assert report["issues"]["high_null_columns"] == []


def test_type_drift_rows_have_line_numbers():
    text = "n,s\n1,a\n2,b\nthree,c\n4,d\n5.5,e\n"
    report = profile_csv(text)
    assert report["issues"]["type_drift_rows"] == [
        {"line": 4, "column": "n", "value": "three", "expected_type": "float"},
    ]
    # The column holds floats (5.5), so ints count as floats and "three" drifts.
    assert _col(report, "n")["type"] == "string"
    assert _col(report, "s")["type"] == "string"


def test_float_column_accepts_ints_without_drift():
    report = profile_csv("v\n1\n2.5\n3\n")
    assert _col(report, "v")["type"] == "float"
    assert report["issues"]["type_drift_rows"] == []


def test_string_dominant_column_has_no_drift():
    report = profile_csv("v\nabc\nabd\n1\n")
    assert report["issues"]["type_drift_rows"] == []


def test_empty_input():
    report = profile_csv("")
    assert report == {
        "dialect": {"delimiter": ",", "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "issues": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift_rows": [],
        },
    }


def test_blank_only_input_is_empty():
    assert profile_csv("\n\n")["columns"] == []


def test_header_only_input():
    report = profile_csv("a,b\n")
    assert report["row_count"] == 0
    col = _col(report, "a")
    assert col["type"] == "string"
    assert col["null_rate"] == 0.0
    assert (col["min"], col["max"], col["distinct_count"]) == (None, None, 0)


def test_all_null_column_is_string_with_no_bounds():
    report = profile_csv("a,b\n1,\n2,  \n")
    col = _col(report, "b")
    assert col["type"] == "string"
    assert (col["min"], col["max"]) == (None, None)
    assert col["null_rate"] == 1.0


def test_sniffs_semicolon_delimiter():
    report = profile_csv("a;b\n1;2\n3;4\n")
    assert report["dialect"]["delimiter"] == ";"
    assert _col(report, "b")["type"] == "int"


def test_explicit_delimiter_overrides_sniffing():
    report = profile_csv("a|b\n1|2\n", delimiter="|")
    assert report["dialect"]["delimiter"] == "|"


def test_report_is_json_serializable_and_deterministic():
    text = "id,when,ok,v\n1,2024-01-01,true,1.5\n2,,false,\n"
    first = profile_csv(text)
    second = profile_csv(text)
    assert first == second
    assert json.loads(json.dumps(first)) == first


def test_quoted_fields_with_delimiters_are_single_cells():
    report = profile_csv('a,b\n"x,y",1\n')
    assert report["row_count"] == 1
    assert _col(report, "a")["distinct_count"] == 1


@pytest.mark.parametrize(
    "bad",
    [None, b"a,b\n1,2\n", 3],
)
def test_non_string_text_raises_type_error(bad):
    with pytest.raises(TypeError):
        profile_csv(bad)


@pytest.mark.parametrize("delimiter", ["", ",,", 1])
def test_invalid_delimiter_raises_value_error(delimiter):
    with pytest.raises(ValueError):
        profile_csv("a,b\n", delimiter=delimiter)


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_threshold_out_of_range_raises_value_error(threshold):
    with pytest.raises(ValueError):
        profile_csv("a\n1\n", high_null_threshold=threshold)


@pytest.mark.parametrize("threshold", ["0.5", True, None])
def test_threshold_wrong_type_raises_type_error(threshold):
    with pytest.raises(TypeError):
        profile_csv("a\n1\n", high_null_threshold=threshold)


def test_csv_error_raises_value_error_with_line():
    huge = "x" * (csv.field_size_limit() + 1)
    with pytest.raises(ValueError, match="line 2"):
        profile_csv("a\n" + huge + "\n")
