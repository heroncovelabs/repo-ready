import json
import unittest

from repo_ready.csv_profiler_d25o4_127 import classify_value, profile_csv


def _column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertIsNone(classify_value(" "))
        self.assertIsNone(classify_value("NULL"))


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,score,active,name\n"
            "1,2.5,true,ann\n"
            "2,3,false,bob\n"
            "3,,TRUE,cy\n"
            "x,1.25,false,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [col["name"] for col in report["columns"]],
            ["id", "score", "active", "name"],
        )
        self.assertEqual(report["row_count"], 4)

        ident = _column(report, "id")
        self.assertEqual(ident["type"], "int")
        self.assertEqual((ident["min"], ident["max"]), (1, 3))
        self.assertEqual(ident["distinct_count"], 4)

        score = _column(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (1.25, 3.0))
        self.assertEqual(score["null_count"], 1)
        self.assertEqual(score["null_rate"], 0.25)

        active = _column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))

        name = _column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 3)
        self.assertEqual((name["min"], name["max"]), ("ann", "cy"))

        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 5,
                    "column": "id",
                    "index": 1,
                    "value": "x",
                    "expected": "int",
                    "actual": "string",
                }
            ],
        )

    def test_ragged_rows_with_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_drift_line_after_multiline_field(self) -> None:
        text = 'note,n\n"two\nlines",1\nok,oops\nfine,3\n'
        report = profile_csv(text, delimiter=",")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(4, "n")])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [1, 3]},
                {"name": "name", "line": 1, "columns": [2, 4]},
            ],
        )
        self.assertEqual(
            [col["index"] for col in report["columns"]], [1, 2, 3, 4, 5]
        )

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,4\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 2, "null_rate": 0.666667, "lines": [2, 3]}],
        )

    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(
                all(not items for items in report["anomalies"].values())
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _column(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertIsNone(col["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["actual"]) for d in drift], [(5, "string")])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_deterministic_json(self) -> None:
        text = "z,a,m\n1,2024-01-01,x\n2,,y\n3,2024-02-01,\n"
        first = json.dumps(profile_csv(text))
        second = json.dumps(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual(
            [col["name"] for col in json.loads(first)["columns"]],
            ["z", "a", "m"],
        )


if __name__ == "__main__":
    unittest.main()
