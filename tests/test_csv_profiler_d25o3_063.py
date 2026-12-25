import json
import unittest

from repo_ready.csv_profiler_d25o3_063 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "position": 1,
                "name": "a",
                "type": "string",
                "row_count": 0,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_mixed_types(self) -> None:
        text = "id,score,active,name\n1,1.5,true,ann\n2,3,false,bob\n3,2.25,true,ann\n"
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "name"])
        self.assertEqual(
            [c["type"] for c in report["columns"]], ["int", "float", "bool", "string"]
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "score")["min"], _column(report, "score")["max"]), (1.5, 3.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(_column(report, "name")["distinct_count"], 2)
        self.assertEqual((_column(report, "name")["min"], _column(report, "name")["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_lines(self) -> None:
        text = "id,qty\n1,5\n2,oops\n\n3,7\n4,2024-01-01\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (5, 7))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "position": 2, "name": "qty", "expected": "int", "actual": "string", "value": "oops"},
                {"line": 6, "position": 2, "name": "qty", "expected": "int", "actual": "iso_date", "value": "2024-01-01"},
            ],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 4, "expected": 3, "actual": 4}],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_field_uses_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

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
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n4,n/a\n"
        report = profile_csv(text)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "name": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])
        with self.assertRaises(ValueError):
            profile_csv(text, null_threshold=1.5)

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-02-29\n"
        day = _column(profile_csv(text), "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_dialect_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["header"], ["a;b"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,x\n3\n,4,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["row_count"], 3)


if __name__ == "__main__":
    unittest.main()
