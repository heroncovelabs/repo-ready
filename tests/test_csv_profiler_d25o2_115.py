import json
import unittest

from repo_ready.csv_profiler_d25o2_115 import classify_value, profile_csv, render_json


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        expected = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            "True": "bool",
            "no": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "hello": "string",
            "": None,
            " NULL ": None,
            "n/a": None,
        }
        for raw, kind in expected.items():
            with self.subTest(raw=raw):
                self.assertEqual(classify_value(raw), kind)


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "id,score,active,label\n1,1.5,true,a\n2,2,false,b\n3,,yes,a\n"
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "label"])
        self.assertEqual(
            _column(report, "id"),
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
        score = _column(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (1.5, 2.0))
        self.assertEqual(score["null_count"], 1)
        self.assertAlmostEqual(score["null_rate"], 0.333333)
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        label = _column(report, "label")
        self.assertEqual((label["type"], label["distinct_count"]), ("string", 2))
        self.assertEqual((label["min"], label["max"]), ("a", "b"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n"
        column = _column(profile_csv(text), "day")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))

    def test_tie_between_kinds_is_string(self) -> None:
        column = _column(profile_csv("v\n1\nx\n"), "v")
        self.assertEqual(column["type"], "string")
        self.assertEqual((column["min"], column["max"]), ("1", "x"))

    def test_semicolon_delimiter_is_sniffed(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


class TestAnomalies(unittest.TestCase):
    def test_type_drift_lines(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\noops,2024-01-03\n4,not-a-date\n"
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual(
            drift,
            [
                {"line": 4, "index": 1, "column": "n", "expected": "int", "actual": "string", "value": "oops"},
                {
                    "line": 5,
                    "index": 2,
                    "column": "d",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "not-a-date",
                },
            ],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_records(self) -> None:
        text = 'a,b\n"multi\nline",1\nx\n'
        ragged = profile_csv(text)["anomalies"]["ragged_rows"]
        self.assertEqual(ragged, [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "columns": [1, 3]}, {"name": "name", "line": 1, "columns": [2, 4]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"index": 2, "name": "b", "null_rate": 0.666667}])
        self.assertEqual(profile_csv(text, high_null_threshold=0.9)["anomalies"]["high_null_columns"], [])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["dialect"]["header_line"], None)
                self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(c["type"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("string", 0.0, None), ("string", 0.0, None)],
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,,2024-01-02\nbad,y\n"
        first = render_json(profile_csv(text))
        self.assertEqual(first, render_json(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
