import json

import pytest

from repo_ready.csv_profiler_m23_b09 import profile_csv

def test_mixed_types_bounds_and_distinct_counts():
    report = profile_csv(
        "id,ratio,active,label\n"
        "01,1,TRUE,zebra\n"
        "-2,2.5,false,apple\n"
        "1,2e1,TRUE,zebra\n"
    )
    columns = report["columns"]
    assert [c["name"] for c in columns] == ["id", "ratio", "active", "label"]
    assert [c["type"] for c in columns] == ["int", "float", "bool", "string"]
    assert [(c["min"], c["max"]) for c in columns] == [
        (-2, 1), (1, 20.0), (False, True), ("apple", "zebra"),
    ]
    assert [c["distinct_count"] for c in columns] == [3, 3, 2, 2]
    assert [c["null_rate"] for c in columns] == [0.0] * 4
    assert report["anomalies"] == []

def test_ragged_rows_count_missing_cells_as_null_and_ignore_extra_cells():
    report = profile_csv("name,count\none,1\nshort\nlong,2,extra\n")
    assert report["row_count"] == 3
    assert report["columns"][1]["null_rate"] == 1 / 3
    assert report["columns"][1]["max"] == 2
    assert report["anomalies"] == [
        {"kind": "ragged_row", "line": 3, "expected_fields": 2, "actual_fields": 1},
        {"kind": "ragged_row", "line": 4, "expected_fields": 2, "actual_fields": 3},
    ]

def test_duplicate_headers_preserve_column_positions():
    report = profile_csv("\nvalue, value,value\n1,true,word\n")
    assert report["header_line"] == 2
    assert report["header"] == ["value"] * 3
    assert [c["type"] for c in report["columns"]] == ["int", "bool", "string"]
    assert report["anomalies"] == [
        {
            "kind": "duplicate_header",
            "line": 2,
            "column": "value",
            "column_index": position,
            "first_column_index": 1,
        }
        for position in (2, 3)
    ]

@pytest.mark.parametrize("text", ["", "\n\r\n", "\ufeff"])
def test_empty_input(text):
    report = profile_csv(text)
    assert report["header"] == report["columns"] == report["anomalies"] == []
    assert report["header_line"] is None
    assert report["row_count"] == 0
    assert report["dialect"]["delimiter"] == ","

def test_header_only_has_no_null_anomalies():
    report = profile_csv("name|count\n")
    assert report["dialect"]["delimiter"] == "|"
    assert report["row_count"] == 0
    assert report["anomalies"] == []
    for column in report["columns"]:
        assert column["type"] == "string"
        assert column["null_rate"] == 0.0
        assert column["distinct_count"] == 0
        assert column["min"] is column["max"] is None

def test_iso_dates_and_invalid_date_drift():
    report = profile_csv("day\n2024-02-29\n2023-01-02\n2023-02-29\n")
    column = report["columns"][0]
    assert column["type"] == "iso_date"
    assert column["min"] == "2023-01-02"
    assert column["max"] == "2024-02-29"
    assert column["distinct_count"] == 3
    assert report["anomalies"] == [{
        "kind": "type_drift",
        "line": 4,
        "column": "day",
        "column_index": 1,
        "expected_type": "iso_date",
        "actual_type": "string",
        "value": "2023-02-29",
    }]

def test_multiline_csv_reports_physical_record_starts():
    report = profile_csv(
        '\ufeffname;count;optional\r\n'
        '"a; ""quoted""\r\nname";1;\r\n'
        '\r\n'
        'b;invalid;NULL\r\n'
        'c;2;yes\r\n'
        'short\r\n'
    )
    assert report["dialect"]["delimiter"] == ";"
    assert report["row_count"] == 4
    assert report["columns"][0]["min"] == 'a; "quoted"\r\nname'
    assert report["columns"][2]["null_rate"] == 0.75
    assert [item["kind"] for item in report["anomalies"]] == [
        "high_null", "type_drift", "ragged_row",
    ]
    high_null, drift, ragged = report["anomalies"]
    assert high_null["line"] == 1
    assert high_null["null_lines"] == [2, 5, 7]
    assert drift["line"] == 5
    assert ragged["line"] == 7

def test_anomaly_on_multiline_record_points_to_first_line():
    report = profile_csv('count,description\n1,a\n2,b\nbad,"first\nsecond"\n')
    assert report["anomalies"][0]["kind"] == "type_drift"
    assert report["anomalies"][0]["line"] == 4

def test_tied_types_fall_back_to_string_and_report_is_deterministic_json():
    text = "item\tqty\ntrue\t1\nword\t2.0\n"
    report = profile_csv(text)
    assert report["dialect"]["delimiter"] == "\t"
    assert [column["type"] for column in report["columns"]] == ["string", "float"]
    assert report["anomalies"] == []
    encoded = json.dumps(report, allow_nan=False)
    assert json.loads(encoded) == report
    assert json.dumps(profile_csv(text), allow_nan=False) == encoded

def test_explicit_delimiter_and_configurable_null_policy():
    report = profile_csv(
        "a:b\nmissing:10\npresent:20\n",
        delimiter=":",
        null_values=("MISSING",),
        high_null_threshold=0.5,
    )
    assert report["columns"][0]["null_rate"] == 0.5
    assert report["anomalies"][0]["kind"] == "high_null"
    assert report["anomalies"][0]["null_lines"] == [2]
    with pytest.raises(ValueError, match="high_null_threshold"):
        profile_csv("", high_null_threshold=1.1)

def test_non_finite_numbers_do_not_enter_json_bounds():
    report = profile_csv("number\n1.5\n2\n1e9999\n")
    assert report["columns"][0]["type"] == "float"
    assert report["columns"][0]["max"] == 2
    assert report["anomalies"][0]["line"] == 4
    json.dumps(report, allow_nan=False)
