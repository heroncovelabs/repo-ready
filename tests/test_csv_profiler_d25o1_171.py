import json
import unittest

from repo_ready.csv_profiler_d25o1_171 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class InferenceTest(unittest.TestCase):
    def test_types_bounds_nulls_and_distinct_counts(self) -> None:
        report = profile_csv(
            "id,price,active,joined,city\n"
            "1,2.5,true,2024-01-31,Oslo\n"
            "2,3,FALSE,2023-12-01,Bergen\n"
            "3,,true,2024-02-29,Oslo\n"
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "joined", "city"])
        self.assertEqual([col["type"] for col in report["columns"]], ["int", "float", "bool", "iso_date", "string"])

        ids = column(report, "id")
        self.assertEqual((ids["min"], ids["max"], ids["distinct_count"]), (1, 3, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3)
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        city = column(report, "city")
        self.assertEqual((city["min"], city["max"], city["distinct_count"]), ("Bergen", "Oslo", 2))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-15\n2024-02-30\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))
        self.assertEqual(day["type_counts"]["string"], 1)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(item["line"], item["value"], item["actual"]) for item in drift], [(4, "2024-02-30", "string")])

    def test_mixed_types_report_drift_with_line_numbers(self) -> None:
        report = profile_csv("qty,note\n1,a\nx,b\n\n3,c\n4.5,d\nyes,e\n")
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual(qty["type_counts"], {"int": 2, "float": 1, "bool": 0, "iso_date": 0, "string": 2})
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.5))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(item["line"], item["name"], item["value"]) for item in drift], [(3, "qty", "x"), (7, "qty", "yes")])
        self.assertEqual(column(report, "note")["type"], "string")

    def test_string_majority_accepts_all_values(self) -> None:
        report = profile_csv("code\nabc\ndef\n7\n")
        self.assertEqual(column(report, "code")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_quoted_multiline_field_reports_record_start_line(self) -> None:
        report = profile_csv('n,text\n1,"two\nlines"\nz,ok\n')
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([item["line"] for item in drift], [4])


class AnomalyTest(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 2, "name": "id", "columns": [0, 2]}, {"line": 2, "name": "name", "columns": [1, 3]}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n3,4\n", high_null_threshold=0.6)
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"column": 1, "name": "b", "null_rate": 2 / 3}])
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class ReportShapeTest(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual((report["row_count"], report["column_count"], report["columns"]), (0, 0, []))
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([(col["type"], col["null_rate"], col["min"]) for col in report["columns"]], [("string", 0.0, None)] * 2)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_delimiter_sniffing_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["column_count"], 2)
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter=",")["column_count"], 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,t\n2,,u,extra\nbad,2024-01-02,v\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([col["name"] for col in json.loads(first)["columns"]], ["x", "y", "x"])


if __name__ == "__main__":
    unittest.main()
