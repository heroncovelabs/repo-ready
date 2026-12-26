import json
import unittest

from repo_ready.csv_profiler_d26o8a_015 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_scalar_kinds(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_invalid_dates_and_infinite_floats_are_strings(self) -> None:
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("2024-13-01"), "string")
        self.assertEqual(classify_value("1e400"), "string")


class TestProfileColumns(unittest.TestCase):
    def test_infers_types_bounds_and_counts(self) -> None:
        text = "id,price,active,joined,name\n1,2.5,true,2024-01-05,ann\n2,3,false,2023-12-31,bob\n3,,yes,2024-03-01,ann\n"
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)

        ids = column(report, "id")
        self.assertEqual((ids["type"], ids["min"], ids["max"], ids["distinct_count"]), ("int", 1, 3, 3))

        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.3333)

        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))

        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"], name["min"], name["max"]), ("string", 2, "ann", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("when\n2024-03-01\n2023-12-31\n2024-02-29\n")
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-03-01"))

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,false\nabc,true\n4,2024-01-01\n"
        report = profile_csv(text)
        qty = column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual(qty["type_counts"], {"int": 3, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(item["line"], item["column"], item["expected"], item["actual"]) for item in drift],
            [(4, "qty", "int", "string"), (5, "flag", "bool", "iso_date")],
        )

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,x\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"column": "b", "index": 2, "null_rate": 0.75}])
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], [])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected_fields": 3, "actual_fields": 2},
                {"line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id, name\n1,a,2,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"column": "id", "indices": [1, 3], "line": 2}, {"column": "name", "indices": [2, 4], "line": 2}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_and_accepts_delimiters(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["max"], 2)

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,a\n2.5,,b,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        second = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
