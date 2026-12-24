import json
import unittest

from repo_ready.csv_profiler_d24a6_084 import classify_cell, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyCell(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_cell("42"), "int")
        self.assertEqual(classify_cell("-3.5e2"), "float")
        self.assertEqual(classify_cell("True"), "bool")
        self.assertEqual(classify_cell("2024-02-29"), "iso_date")
        self.assertEqual(classify_cell("2023-02-29"), "string")
        self.assertEqual(classify_cell("hello"), "string")
        self.assertIsNone(classify_cell("  "))
        self.assertIsNone(classify_cell("N/A"))


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,active,name\n1,2.5,true,bob\n2,3,false,amy\n3,x,true,carl\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "name"])
        identifier = _column(report, "id")
        self.assertEqual((identifier["type"], identifier["min"], identifier["max"]), ("int", 1, 3))
        score = _column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", 2.5, 3.0))
        self.assertEqual(score["distinct_count"], 3)
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = _column(report, "name")
        self.assertEqual((name["type"], name["min"], name["max"]), ("string", "amy", "carl"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "index": 1,
                    "name": "score",
                    "value": "x",
                    "expected": "float",
                    "actual": "string",
                }
            ],
        )

    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,\"multi\nline\",7,8\n9,10,11\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nx, y ,x,y,z\n1,2,3,4,5\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "x", "columns": [0, 2], "line": 2},
                {"name": "y", "columns": [1, 3], "line": 2},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "k,v\n1,\n2,null\n3,x\n4,y\n5,\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "v")["null_rate"], 0.6)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "v", "null_rate": 0.6, "lines": [2, 3, 6]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.7)["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n  \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertEqual(sum(len(v) for v in report["anomalies"].values()), 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            _column(report, "b"),
            {
                "index": 1,
                "name": "b",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-13-01\n2024-01-15\n"
        report = profile_csv(text)
        when = _column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(
            [(d["line"], d["actual"]) for d in report["anomalies"]["type_drift"]],
            [(4, "string")],
        )

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_deterministic_json(self) -> None:
        text = "a,b,a\n1,x,2024-01-01\n2.5,,y\n3\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
