import json

from repo_ready.csv_profiler_d26o7b_151 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def _anoms(report, kind):
    return [a for a in report["anomalies"] if a["type"] == kind]


# C1: type inference, null rates, distinct counts, bounds

def test_infers_int_float_bool_date_string_types():
    text = "i,f,b,d,s\n1,1.5,true,2024-01-01,abc\n2,2.5,FALSE,2024-02-01,def\n"
    report = profile_csv(text)
    assert _col(report, "i")["type"] == "int"
    assert _col(report, "f")["type"] == "float"
    assert _col(report, "b")["type"] == "bool"
    assert _col(report, "d")["type"] == "iso_date"
    assert _col(report, "s")["type"] == "string"


def test_int_counts_as_float_once_column_holds_a_float():
    report = profile_csv("n\n1\n2.5\n3\n")
    col = _col(report, "n")
    assert col["type"] == "float"
    assert col["drift_count"] == 0
    assert _anoms(report, "type_drift") == []
    assert col["min"] == 1.0 and col["max"] == 3.0


def test_null_rate_distinct_count_and_bounds():
    report = profile_csv("v\n5\n\n  \n5\n-2\n")
    col = _col(report, "v")
    assert col["null_count"] == 1
    assert col["null_rate"] == 0.25
    assert col["distinct_count"] == 2
    assert col["min"] == -2 and col["max"] == 5
    assert report["row_count"] == 4


def test_values_are_stripped_before_classification():
    report = profile_csv("a, b \n 1 , 2.0 \n")
    assert _col(report, "a")["type"] == "int"
    assert _col(report, "b")["type"] == "float"
    assert _col(report, "a")["name"] == "a"


def test_bool_column_has_no_bounds():
    col = _col(profile_csv("b\ntrue\nfalse\n"), "b")
    assert col["type"] == "bool"
    assert col["min"] is None and col["max"] is None


def test_string_bounds_are_lexicographic():
    col = _col(profile_csv("s\nbanana\napple\ncherry\n"), "s")
    assert col["min"] == "apple" and col["max"] == "cherry"


def test_delimiter_is_detected_from_consistent_fields():
    report = profile_csv("x;y\n1;2\n3;4\n")
    assert report["dialect"]["delimiter"] == ";"
    assert report["column_count"] == 2
    assert report["dialect"]["quotechar"] == '"'


def test_quoted_field_with_embedded_delimiter_is_one_cell():
    report = profile_csv('a,b\n"x,y",1\n')
    assert report["column_count"] == 2
    assert _col(report, "a")["distinct_count"] == 1


# C2: ragged rows, duplicate headers, high-null columns, type drift with lines

def test_ragged_rows_report_exact_line_numbers():
    report = profile_csv("a,b\n1,2\n3\n4,5,6\n")
    ragged = _anoms(report, "ragged_row")
    assert [(a["line"], a["expected_fields"], a["actual_fields"]) for a in ragged] == [
        (3, 2, 1),
        (4, 2, 3),
    ]


def test_short_row_missing_fields_count_as_null():
    report = profile_csv("a,b\n1,2\n3\n")
    assert _col(report, "b")["null_count"] == 1


def test_duplicate_header_names_are_reported_on_header_line():
    report = profile_csv("id,name,id\n1,x,2\n")
    dups = _anoms(report, "duplicate_header")
    assert len(dups) == 1
    assert dups[0]["name"] == "id"
    assert dups[0]["line"] == 1
    assert dups[0]["columns"] == [0, 2]


def test_high_null_column_is_flagged_at_threshold():
    report = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
    high = _anoms(report, "high_null")
    assert [a["column"] for a in high] == ["b"]
    assert high[0]["null_rate"] == 0.75


def test_high_null_threshold_is_configurable():
    text = "a,b\n1,\n2,x\n"
    assert _anoms(profile_csv(text), "high_null") != []
    assert _anoms(profile_csv(text, high_null_threshold=0.9), "high_null") == []


def test_type_drift_reports_exact_line_number():
    report = profile_csv("n\n1\n2\nx\n3\n")
    drift = _anoms(report, "type_drift")
    assert len(drift) == 1
    assert drift[0]["line"] == 4
    assert drift[0]["value"] == "x"
    assert drift[0]["expected_type"] == "int"
    assert drift[0]["observed_type"] == "string"
    assert _col(report, "n")["drift_count"] == 1


def test_drift_in_short_column_is_reported():
    report = profile_csv("n\n1\n2\nx\n3\n")
    assert any(a["line"] == 4 for a in _anoms(report, "type_drift"))


def test_drift_line_numbers_account_for_quoted_multiline_fields():
    report = profile_csv('a,b\n"line1\nline2",1\n2,x\n')
    drift = _anoms(report, "type_drift")
    assert drift[0]["line"] == 4


def test_most_common_type_decides_column_type():
    report = profile_csv("d\n2024-01-01\n2024-01-02\nnope\n")
    col = _col(report, "d")
    assert col["type"] == "iso_date"
    assert [a["line"] for a in _anoms(report, "type_drift")] == [4]


def test_invalid_iso_date_shaped_value_is_string():
    report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-03-01\n")
    assert _col(report, "d")["type"] == "iso_date"
    drift = _anoms(report, "type_drift")
    assert [(a["line"], a["value"]) for a in drift] == [(3, "2024-02-30")]


# C3: deterministic, JSON-serializable, sorted by column order

def test_report_is_json_serializable_and_deterministic():
    text = "b,a\n1,x\n2.5,y\nz,\n"
    first = profile_csv(text)
    second = profile_csv(text)
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_columns_follow_header_order():
    report = profile_csv("zeta,alpha,mid\n1,2,3\n")
    assert [c["name"] for c in report["columns"]] == ["zeta", "alpha", "mid"]
    assert [c["index"] for c in report["columns"]] == [0, 1, 2]


def test_anomalies_sorted_by_line():
    report = profile_csv("a,b\n1\nx,2,3\n")
    lines = [a["line"] for a in report["anomalies"] if "line" in a]
    assert lines == sorted(lines)


# C4: empty inputs, ISO dates, mixed types

def test_empty_input_produces_empty_report():
    report = profile_csv("")
    assert report["columns"] == []
    assert report["anomalies"] == []
    assert report["row_count"] == 0
    assert report["column_count"] == 0


def test_header_only_input_has_zero_rows_and_no_high_null():
    report = profile_csv("a,b\n")
    assert report["row_count"] == 0
    assert [c["name"] for c in report["columns"]] == ["a", "b"]
    assert _anoms(report, "high_null") == []
    assert _col(report, "a")["null_rate"] == 0.0


def test_blank_lines_are_skipped_but_counted_for_line_numbers():
    report = profile_csv("a\n1\n\nx\n")
    assert report["row_count"] == 2
    assert _anoms(report, "type_drift")[0]["line"] == 4


def test_iso_date_bounds_and_leap_day():
    report = profile_csv("d\n2024-02-29\n2023-12-31\n2024-01-15\n")
    col = _col(report, "d")
    assert col["type"] == "iso_date"
    assert col["min"] == "2023-12-31"
    assert col["max"] == "2024-02-29"
    assert _anoms(report, "type_drift") == []


def test_all_null_column_is_string_with_no_bounds():
    col = _col(profile_csv("a,b\n1,\n2,\n"), "b")
    assert col["type"] == "string"
    assert col["min"] is None and col["max"] is None
    assert col["null_rate"] == 1.0


def test_mixed_types_report_drift_for_minority_cells():
    report = profile_csv("m\n1\n2\nx\n3\ntrue\n")
    drift = _anoms(report, "type_drift")
    assert [(a["line"], a["observed_type"]) for a in drift] == [
        (4, "string"),
        (6, "bool"),
    ]


def test_tie_is_broken_by_first_occurrence():
    report = profile_csv("m\nx\n1\n")
    assert _col(report, "m")["type"] == "string"
    assert [a["line"] for a in _anoms(report, "type_drift")] == [3]
