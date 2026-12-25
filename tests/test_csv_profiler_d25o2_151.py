import json
import unittest

from repo_ready.csv_profiler_d25o2_151 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value(" 42 "), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for token in ("", "  ", "NA", "n/a", "null", "None", "NaN"):
            self.assertIsNone(classify_value(token), token)

    def test_invalid_iso_date_is_string(self) -> None:
        self.assertEqual(classify_value("2023-02-30"), "string")
        self.assertEqual(classify_value("2023-2-3"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(report["ok"])
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertTrue(report["ok"])

    def test_mixed_types(self) -> None:
        text = (
            "id,score,active,label,joined\n"
            "1,1.5,true,x,2024-01-02\n"
            "2,2,false,y,2023-12-31\n"
            "3,-0.5,TRUE,x,2024-03-01\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("label", "string"),
                ("joined", "iso_date"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        score = _column(report, "score")
        self.assertEqual((score["min"], score["max"]), (-0.5, 2.0))
        self.assertEqual(score["type_counts"], {"int": 1, "float": 2})
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        label = _column(report, "label")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("x", "y"))
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertTrue(report["ok"])

    def test_iso_dates(self) -> None:
        text = "day\n2024-02-29\n2023-01-15\n\n2024-12-01\n"
        col = profile_csv(text)["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-01-15")
        self.assertEqual(col["max"], "2024-12-01")
        self.assertEqual(col["distinct_count"], 3)

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "n,when\n1,2024-01-01\n2,2024-01-02\noops,2024-01-03\n4,soon\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "index": 0,
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                },
                {
                    "line": 5,
                    "column": "when",
                    "index": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "soon",
                },
            ],
        )
        self.assertFalse(report["ok"])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 4, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)
        self.assertFalse(report["ok"])

    def test_multiline_field_line_numbers(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "indices": [0, 2], "line": 2},
                {"name": "name", "indices": [1, 3], "line": 2},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,4\n4,\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "b")["null_rate"], 0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"name": "b", "index": 1, "null_rate": 0.75}],
        )
        strict = profile_csv(text, high_null_threshold=0.8)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])

    def test_dialect_sniffing_and_override(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        forced = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(forced["dialect"], {"delimiter": "|", "quotechar": '"'})

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n1,x,2024-01-01\n2,,bad\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(
            [col["name"] for col in json.loads(first)["columns"]], ["z", "a", "a"]
        )


if __name__ == "__main__":
    unittest.main()
