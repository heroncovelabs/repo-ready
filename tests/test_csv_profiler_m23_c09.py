import json
import unittest

from repo_ready.csv_profiler_m23_c09 import classify_cell, profile_csv


def column(report: dict, position: int) -> dict:
    return report["columns"][position - 1]


class ClassifyCellTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_cell(" 42 "), ("int", 42))
        self.assertEqual(classify_cell("-1.5e2"), ("float", -150.0))
        self.assertEqual(classify_cell("Yes"), ("bool", True))
        self.assertEqual(classify_cell("N/A"), ("null", None))
        self.assertEqual(classify_cell("2024-02-29"), ("iso_date", "2024-02-29"))
        self.assertEqual(classify_cell("2023-02-29"), ("string", "2023-02-29"))
        self.assertEqual(classify_cell("nan"), ("string", "nan"))


class ProfileCsvTestCase(unittest.TestCase):
    def test_infers_types_nulls_distinct_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-31,bob\n"
            "2,10,false,2023-12-01,amy\n"
            "3,,yes,,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual(
            column(report, 1),
            {
                "name": "id",
                "position": 1,
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
                "drift_count": 0,
            },
        )
        price = column(report, 2)
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 9.5, 10.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = column(report, 3)
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = column(report, 5)
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual((name["min"], name["max"]), ("amy", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-03-01\n")
        day = column(report, 1)
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"], day["distinct_count"]), ("2023-11-15", "2024-03-01", 2))

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,when\n1,2024-01-01\n2,soon\nmany,2024-01-03\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual(column(report, 1)["type"], "int")
        self.assertEqual((column(report, 1)["min"], column(report, 1)["max"]), (1, 4))
        self.assertEqual(column(report, 2)["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": "when", "position": 2, "expected": "iso_date", "actual": "string", "value": "soon"},
                {"line": 4, "column": "qty", "position": 1, "expected": "int", "actual": "string", "value": "many"},
            ],
        )

    def test_int_and_float_merge_and_string_ties_accept_all(self) -> None:
        report = profile_csv("a,b\n1,x\n2.5,3\n")
        self.assertEqual(column(report, 1)["type"], "float")
        self.assertEqual(column(report, 2)["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows_use_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, 3)["null_count"], 1)
        self.assertEqual(column(report, 3)["max"], 8)

    def test_multiline_quoted_field_reports_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "positions": [1, 3]},
                {"name": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.666667, "null_lines": [2, 3]}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.9)["anomalies"]["high_null_columns"], [])
        with self.assertRaises(ValueError):
            profile_csv(text, high_null_threshold=1.5)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, 1)["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_dialect_sniffing_and_override(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(len(report["columns"]), 2)
        forced = profile_csv("a;b\n1;2\n", delimiter=",")
        self.assertEqual([c["name"] for c in forced["columns"]], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2\nfoo,2024-01-01,3.5\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
