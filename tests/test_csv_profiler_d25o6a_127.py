import json
import unittest

from repo_ready.csv_profiler_d25o6a_127 import (
    BOOL,
    FLOAT,
    INT,
    ISO_DATE,
    STRING,
    infer_value_type,
    profile_csv,
)


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report, kind):
    return [item for item in report["anomalies"] if item["kind"] == kind]


class InferValueTypeTest(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("42"), INT)
        self.assertEqual(infer_value_type("-7"), INT)
        self.assertEqual(infer_value_type("3.5"), FLOAT)
        self.assertEqual(infer_value_type("1e3"), FLOAT)
        self.assertEqual(infer_value_type("TRUE"), BOOL)
        self.assertEqual(infer_value_type("2024-02-29"), ISO_DATE)
        self.assertEqual(infer_value_type("hello"), STRING)

    def test_invalid_dates_and_special_floats_are_strings(self) -> None:
        self.assertEqual(infer_value_type("2023-02-29"), STRING)
        self.assertEqual(infer_value_type("2024-2-1"), STRING)
        self.assertEqual(infer_value_type("nan"), STRING)
        self.assertEqual(infer_value_type("inf"), STRING)


class ProfileCsvTest(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,2.5,true,bob\n"
            "2,3,false,alice\n"
            "3,,true,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)

        ids = _column(report, "id")
        self.assertEqual((ids["type"], ids["min"], ids["max"]), (INT, 1, 3))
        self.assertEqual(ids["distinct_count"], 3)

        price = _column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), (FLOAT, 2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)

        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), (BOOL, False, True))
        self.assertEqual(active["distinct_count"], 2)

        name = _column(report, "name")
        self.assertEqual((name["type"], name["min"], name["max"]), (STRING, "alice", "carol"))
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "n,label\n1,a\n2,b\nthree,c\n4,d\n2024-01-01,e\n"
        report = profile_csv(text)
        column = _column(report, "n")
        self.assertEqual(column["type"], INT)
        self.assertEqual((column["min"], column["max"]), (1, 4))
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {"kind": "type_drift", "line": 4, "column": "n", "index": 0,
                 "expected": INT, "actual": STRING},
                {"kind": "type_drift", "line": 6, "column": "n", "index": 0,
                 "expected": INT, "actual": ISO_DATE},
            ],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'id,note\n1,"line one\nline two"\n2,ok,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [{"kind": "ragged_row", "line": 4, "expected": 2, "actual": 3}],
        )

    def test_duplicate_headers(self) -> None:
        text = "id,name,id,name,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "column": "id", "indices": [0, 2]},
                {"kind": "duplicate_header", "line": 1, "column": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "column": "b", "index": 1,
              "null_rate": 0.666667, "lines": [2, 3]}],
        )
        self.assertEqual(_kinds(profile_csv(text, high_null_threshold=0.7), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(c["name"], c["type"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("a", STRING, 0.0, None), ("b", STRING, 0.0, None)],
        )
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-02-29\n"
        column = _column(profile_csv(text), "when")
        self.assertEqual(column["type"], ISO_DATE)
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))

    def test_dialect_sniffing_and_override(self) -> None:
        text = "a;b\n1;x\n2;y\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(len(report["columns"]), 2)
        forced = profile_csv(text, delimiter=",")
        self.assertEqual([c["name"] for c in forced["columns"]], ["a;b"])

    def test_report_is_deterministic_json(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\nbad,y\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [(a["kind"], a.get("line")) for a in json.loads(first)["anomalies"]]
        self.assertEqual(
            lines,
            [
                ("duplicate_header", 1),
                ("ragged_row", 3),
                ("type_drift", 3),
                ("high_null", None),
            ],
        )


if __name__ == "__main__":
    unittest.main()
