import json
import unittest

from repo_ready.csv_profiler_d26o8a_115 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        expected = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            "true": "bool",
            "No": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "20240101": "int",
            "inf": "string",
            "hello": "string",
            "": None,
            " NA ": None,
            "null": None,
        }
        for value, value_type in expected.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), value_type)


class TestColumnProfiles(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,score,active,name\n"
            "1,2,true,bob\n"
            "2,3.5,false,alice\n"
            "3,,yes,carol\n"
            "4,-1,no,alice\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "name"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3])
        self.assertEqual(
            _column(report, "id"),
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 4,
                "min": 1,
                "max": 4,
            },
        )
        score = _column(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (-1.0, 3.5))
        self.assertEqual((score["null_count"], score["null_rate"]), (1, 0.25))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        name = _column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 3))
        self.assertEqual((name["min"], name["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-01-15\n"
        column = profile_csv(text)["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(column["distinct_count"], 3)

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\noops,2024-01-03\n4,soon\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "int")
        self.assertEqual(_column(report, "n")["max"], 4)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "column": "n", "index": 0, "value": "oops", "expected": "int", "actual": "string"},
                {"line": 5, "column": "d", "index": 1, "value": "soon", "expected": "iso_date", "actual": "string"},
            ],
        )

    def test_multiline_record_uses_start_line(self) -> None:
        text = 'n,note\n1,"two\nlines"\nx,ok\n2,fine\n'
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual([item["line"] for item in drift], [4])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "columns": [0, 2]},
                {"name": "name", "line": 2, "columns": [1, 3]},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.666667}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.7)["anomalies"]["high_null_columns"], [])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertIsNone(report["header_line"])
                self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(c["type"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("string", 0.0, None), ("string", 0.0, None)],
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_dialect_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual(report["column_count"], 2)
        explicit = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(explicit["dialect"]["delimiter"], "|")

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,when,flag\r\n1,2024-01-01,true\r\n2,,false\r\nz,2024-01-03\r\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["row_count"], 3)


if __name__ == "__main__":
    unittest.main()
