import json
import unittest

from repo_ready.csv_profiler_d25o4_139 import classify_value, profile_csv


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_invalid_dates_and_non_finite_floats_are_strings(self) -> None:
        self.assertEqual(classify_value("2023-02-30"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("inf"), "string")


class TestColumnProfiles(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self) -> None:
        text = (
            "id,price,active,label\n"
            "1,2.5,true,a\n"
            "2,3,false,b\n"
            "3,,true,a\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [("id", "int"), ("price", "float"), ("active", "bool"), ("label", "string")],
        )
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)
        self.assertEqual(column(report, "id")["min"], 1)
        self.assertEqual(column(report, "id")["max"], 3)
        self.assertEqual(column(report, "active")["distinct_count"], 2)
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day,note\n2024-03-01,x\n2023-12-31,y\n2024-01-15,z\n"
        day = column(profile_csv(text), "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["min"], "2023-12-31")
        self.assertEqual(day["max"], "2024-03-01")
        self.assertEqual(day["distinct_count"], 3)

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "id,when\n1,2024-01-01\n2,2024-01-02\noops,2024-01-03\n4,soon\n"
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["column"], d["expected"], d["actual"], d["value"]) for d in drift],
            [
                (4, "id", "int", "string", "oops"),
                (5, "when", "iso_date", "string", "soon"),
            ],
        )

    def test_drift_values_are_excluded_from_bounds(self) -> None:
        text = "n\n5\n7\nzzz\n"
        n = column(profile_csv(text), "n")
        self.assertEqual((n["min"], n["max"]), (5, 7))

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 2, "null_rate": 0.666667}],
        )
        strict = profile_csv(text, high_null_threshold=0.9)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_blank_lines_and_multiline_cells(self) -> None:
        text = '\na,b\n1,"two\nlines"\n\n3\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 6, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        text = "id,name,id,name,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [1, 3]},
                {"name": "name", "line": 1, "columns": [2, 4]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_semicolon_dialect_is_sniffed(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"]), ("string", 0.0, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,true,2024-01-01\n2.5,,b\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["index"] for c in json.loads(first)["columns"]], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
