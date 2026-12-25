import json
import unittest

from repo_ready.csv_profiler_d24e1_096 import profile_csv

REPORT_KEYS = {"dialect", "header_line", "row_count", "column_count", "columns", "anomalies"}
COLUMN_KEYS = {"index", "name", "type", "null_count", "null_rate", "distinct_count", "min", "max"}


def by_kind(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-31,ann\n"
            "2,3,false,2023-12-01,bob\n"
            "3,-1.25,TRUE,2024-02-29,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(set(report), REPORT_KEYS)
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], [])
        columns = report["columns"]
        for column in columns:
            self.assertEqual(set(column), COLUMN_KEYS)
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in columns], [1, 2, 3, 4, 5])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-1.25, 3.0))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("2023-12-01", "2024-02-29"))
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("ann", "bob"))
        self.assertEqual([c["distinct_count"] for c in columns], [3, 3, 3, 3, 2])

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        text = "day\n2024-01-01\n2024-02-30\n2024-03-15\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-03-15"))
        self.assertEqual(by_kind(report, "type_drift"), [{
            "kind": "type_drift",
            "line": 3,
            "column": 1,
            "name": "day",
            "expected": "iso_date",
            "actual": "string",
            "value": "2024-02-30",
        }])

    def test_mixed_types_report_drift_with_line_numbers(self) -> None:
        text = "qty,label\n1,a\n2,b\n\nx,c\n4,d\n2024-05-06,e\n"
        report = profile_csv(text)
        qty = report["columns"][0]
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(qty["distinct_count"], 5)
        drift = by_kind(report, "type_drift")
        self.assertEqual([(a["line"], a["actual"], a["value"]) for a in drift], [
            (5, "string", "x"),
            (7, "iso_date", "2024-05-06"),
        ])

    def test_tied_types_fall_back_to_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_ints_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "float")
        self.assertEqual((column["min"], column["max"]), (1.0, 3.0))
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(by_kind(report, "ragged_row"), [
            {"kind": "ragged_row", "line": 3, "column": 0, "expected": 3, "actual": 2},
            {"kind": "ragged_row", "line": 4, "column": 0, "expected": 3, "actual": 4},
        ])
        c = report["columns"][2]
        self.assertEqual((c["null_count"], c["max"]), (1, 8))

    def test_multiline_quoted_field_reports_start_line(self) -> None:
        text = 'a,b\n1,"line one\nline two"\n2,x,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([a["line"] for a in by_kind(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name\n1,a,2,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(by_kind(report, "duplicate_header"), [
            {"kind": "duplicate_header", "line": 2, "column": 3, "name": "id", "first_column": 1},
            {"kind": "duplicate_header", "line": 2, "column": 4, "name": "name", "first_column": 2},
        ])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,x\n"
        report = profile_csv(text)
        b = report["columns"][1]
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(by_kind(report, "high_null"), [
            {"kind": "high_null", "line": 1, "column": 2, "name": "b", "null_rate": 0.75},
        ])
        self.assertEqual(by_kind(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0], {
            "index": 1, "name": "a", "type": "string", "null_count": 0,
            "null_rate": 0.0, "distinct_count": 0, "min": None, "max": None,
        })
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_and_accepts_delimiters(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,x,2024-01-01\n2,y\nz,,1\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [a["line"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
