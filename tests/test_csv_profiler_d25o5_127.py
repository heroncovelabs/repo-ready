import json
import unittest

from repo_ready.csv_profiler_d25o5_127 import detect_delimiter, infer_kind, profile_csv


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class InferKindTest(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(infer_kind("42"), "int")
        self.assertEqual(infer_kind("-7"), "int")
        self.assertEqual(infer_kind("3.5"), "float")
        self.assertEqual(infer_kind("1e3"), "float")
        self.assertEqual(infer_kind("TRUE"), "bool")
        self.assertEqual(infer_kind("2024-02-29"), "iso_date")
        self.assertEqual(infer_kind("2023-02-29"), "string")
        self.assertEqual(infer_kind("nan"), "string")
        self.assertEqual(infer_kind("hello"), "string")


class DialectTest(unittest.TestCase):
    def test_detects_delimiter(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n"), "\t")
        self.assertEqual(detect_delimiter("single\n"), ",")

    def test_semicolon_input_is_profiled(self) -> None:
        report = profile_csv("a;b\n1;x\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])


class ProfileTest(unittest.TestCase):
    def test_column_types_and_bounds(self) -> None:
        text = "id,price,active,joined,name\n" "1,2.5,true,2024-01-05,bob\n" "3,1,false,2023-12-31,amy\n" "2,,true,2024-03-01,bob\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(
            column(report, "id"),
            {
                "position": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 1.0, 2.5))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 2)
        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"], name["min"], name["max"]), ("string", 2, "amy", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2021-07-04\n2023-02-29\n")
        day = column(report, "day")
        self.assertEqual((day["type"], day["min"], day["max"]), ("iso_date", "2021-07-04", "2024-02-29"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "day",
                    "position": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2023-02-29",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        report = profile_csv("qty,code\n1,a\n2,b\nmany,c\n4,5\n")
        qty = column(report, "qty")
        self.assertEqual((qty["type"], qty["min"], qty["max"], qty["distinct_count"]), ("int", 1, 4, 4))
        drift = [(item["line"], item["column"], item["actual"]) for item in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(4, "qty", "string"), (5, "code", "int")])

    def test_ties_prefer_earlier_type(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "int")

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_record_reports_first_line(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected_fields": 2, "actual_fields": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "positions": [1, 3]},
                {"name": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "name", "id", "name", "x"])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n4,n/a\n")
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.75, "null_lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv("a,b\n1,\n2,x\n3,y\n4,z\n")["anomalies"]["high_null_columns"], [])
        lowered = profile_csv("a,b\n1,\n2,x\n3,y\n4,z\n", high_null_threshold=0.25)
        self.assertEqual([item["column"] for item in lowered["anomalies"]["high_null_columns"]], ["b"])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {
                "position": 1,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_report_is_deterministic_and_json_serialisable(self) -> None:
        text = "id,when,score\n1,2024-01-01,0.5\n2,bad,\nx,2024-01-02,1\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(first)["columns"][1]["type"], "iso_date")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b")
        with self.assertRaises(ValueError):
            profile_csv("a,b", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a,b", delimiter=";;")


if __name__ == "__main__":
    unittest.main()
