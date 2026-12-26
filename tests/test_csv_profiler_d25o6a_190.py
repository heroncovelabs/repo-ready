import json
import unittest

from repo_ready.csv_profiler_d25o6a_190 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_cell_types(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "True": "bool",
            "no": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            "nan": "string",
            "inf": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "20240101": "int",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,active,label\n1,2.5,true,b\n2,3,false,a\n3,-1.25,yes,b\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "label"])
        self.assertEqual(
            _column(report, "id"),
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "type_counts": {"int": 3},
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        score = _column(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (-1.25, 3.0))
        active = _column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))
        label = _column(report, "label")
        self.assertEqual(label["type"], "string")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("a", "b"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "id,qty\n1,5\n2,abc\n\n3,7\nx,8\n"
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual(
            drift,
            [
                {"line": 3, "index": 1, "name": "qty", "expected": "int", "actual": "string", "value": "abc"},
                {"line": 6, "index": 0, "name": "id", "expected": "int", "actual": "string", "value": "x"},
            ],
        )

    def test_multiline_quoted_field_uses_start_line(self) -> None:
        text = 'id,note\n1,"first\nsecond"\n2,x\nbad,ok\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [5])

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
        column_c = _column(report, "c")
        self.assertEqual(column_c["null_count"], 1)
        self.assertEqual(column_c["null_rate"], 0.333333)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "indexes": [0, 2]},
                {"name": "name", "line": 1, "indexes": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3])

    def test_high_null_columns(self) -> None:
        text = "id,maybe\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "maybe", "null_rate": 0.666667, "null_lines": [2, 3]}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.9)["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n\n2024-01-15\nsoon\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(day["distinct_count"], 4)
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [6])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["row_count"], 0)
        self.assertEqual(
            [(c["type"], c["null_rate"], c["min"]) for c in header_only["columns"]],
            [("string", 0.0, None), ("string", 0.0, None)],
        )

    def test_dialect_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["dialect"]["delimiter"], "|")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,when,flag\n1,2024-01-01,true\n2,,maybe\n3,2024-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
