import json
import unittest

from repo_ready.csv_profiler_d25o1_159 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        expected = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            "TRUE": "bool",
            "no": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "hello": "string",
            "": None,
            "N/A": None,
            "null": None,
        }
        for value, value_type in expected.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), value_type)


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,9.5,true,apple\n"
            "2,3,false,banana\n"
            "3,12.25,yes,cherry\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4])
        self.assertEqual(
            _column(report, "id"),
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
        price = _column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 3.0, 12.25))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", None, None))
        name = _column(report, "name")
        self.assertEqual((name["type"], name["min"], name["max"]), ("string", "apple", "cherry"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "id,qty\n1,5\n2,oops\n\n3,7\nx,8\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "position": 2, "name": "qty", "value": "oops", "expected": "int", "actual": "string"},
                {"line": 6, "position": 1, "name": "id", "value": "x", "expected": "int", "actual": "string"},
            ],
        )
        # Bounds only consider values that fit the inferred type.
        self.assertEqual((_column(report, "qty")["min"], _column(report, "qty")["max"]), (5, 8))

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'id,note\n1,"line one\nline two"\n2,ok,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 3}])

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id,name,x\n1,a,2,b,3\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "positions": [1, 3]},
                {"name": "name", "line": 2, "positions": [2, 4]},
            ],
        )
        self.assertEqual(report["column_count"], 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "b")["null_rate"], 0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": 0.75}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], [])
        with self.assertRaises(ValueError):
            profile_csv(text, high_null_threshold=1.5)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", chr(0xFEFF)):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["dialect"]["delimiter"], ",")

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        column = _column(report, "a")
        self.assertEqual((column["type"], column["null_rate"], column["min"]), ("string", 0.0, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        column = _column(report, "when")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 5, "position": 1, "name": "when", "value": "2024-13-01", "expected": "iso_date", "actual": "string"}],
        )

    def test_dialect_sniffing_and_override(self) -> None:
        text = "a;b\n1;x\n2;y\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv(text)["column_count"], 2)
        self.assertEqual(profile_csv(text, delimiter=",")["column_count"], 1)

    def test_deterministic_json_serializable(self) -> None:
        text = "id,score,when\n1,2.5,2024-01-01\n2,,2024-01-02\n3,x\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["columns"][1]["name"], "score")


if __name__ == "__main__":
    unittest.main()
