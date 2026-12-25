import json
import unittest

from repo_ready.csv_profiler_d25o2_027 import classify_value, profile_csv


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        expected = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            "true": "bool",
            "FALSE": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024/01/01": "string",
            "hello": "string",
            "": None,
            " NA ": None,
            "null": None,
        }
        for value, kind in expected.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), kind)


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,price,active,name\n1,2.5,true,bob\n2,3,false,alice\n3,,true,bob\n"
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual(report["row_count"], 3)

        self.assertEqual(
            column(report, "id"),
            {
                "index": 1,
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
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 2.5, 3.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.333333))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "id,score\n1,10\n2,oops\n3,30\nx,40\n"
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual(
            drift,
            [
                {"line": 3, "index": 2, "column": "score", "expected": "int", "actual": "string", "value": "oops"},
                {"line": 5, "index": 1, "column": "id", "expected": "int", "actual": "string", "value": "x"},
            ],
        )

    def test_drift_values_excluded_from_bounds(self) -> None:
        score = column(profile_csv("score\n5\nbad\n9\n"), "score")
        self.assertEqual((score["min"], score["max"], score["distinct_count"]), (5, 9, 3))

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_physical_lines(self) -> None:
        text = 'a,b\n1,"multi\nline"\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "columns": [1, 3]}, {"name": "name", "line": 1, "columns": [2, 4]}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"index": 2, "name": "b", "null_rate": 0.75}])
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        when = column(report, "when")
        self.assertEqual((when["type"], when["min"], when["max"]), ("iso_date", "2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 5, "index": 1, "column": "when", "expected": "iso_date", "actual": "string", "value": "2024-13-01"}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])
                self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["min"], None)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_leading_blank_lines_shift_header_line(self) -> None:
        report = profile_csv("\na,b\n1,2\n3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["type"] for col in report["columns"]], ["int", "int"])

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_deterministic_json(self) -> None:
        text = "id,id,when,v\n1,2,2024-01-01,true\n2,x,,\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
