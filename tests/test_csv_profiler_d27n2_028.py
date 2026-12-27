import json
import unittest

from repo_ready.csv_profiler_d27n2_028 import (
    BOOL,
    FLOAT,
    INT,
    ISO_DATE,
    STRING,
    classify_value,
    profile_csv,
)


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("-42"), INT)
        self.assertEqual(classify_value("3.5"), FLOAT)
        self.assertEqual(classify_value("1e3"), FLOAT)
        self.assertEqual(classify_value("TRUE"), BOOL)
        self.assertEqual(classify_value("2024-02-29"), ISO_DATE)
        self.assertEqual(classify_value("2023-02-29"), STRING)
        self.assertEqual(classify_value("20240101"), INT)
        self.assertEqual(classify_value("nan"), STRING)


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,active,label\n1,2.5,true,b\n2,3,false,a\n3,10.25,true,a\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 4)
        self.assertEqual(
            column(report, "id"),
            {
                "index": 1,
                "name": "id",
                "type": INT,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        score = column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), (FLOAT, 2.5, 10.25))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), (BOOL, False, True))
        label = column(report, "label")
        self.assertEqual((label["type"], label["distinct_count"]), (STRING, 2))
        self.assertEqual((label["min"], label["max"]), ("a", "b"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "id,qty\n1,5\n2,oops\n\n3,7\nx,8\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], INT)
        self.assertEqual(column(report, "qty")["max"], 8)
        self.assertEqual(column(report, "id")["max"], 3)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": 2, "name": "qty", "value": "oops", "expected": INT, "actual": STRING},
                {"line": 6, "column": 1, "name": "id", "value": "x", "expected": INT, "actual": STRING},
            ],
        )

    def test_quoted_newline_keeps_start_line(self) -> None:
        text = 'id,note\n1,"multi\nline"\n2,ok\nbad,fine\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(item["line"], item["value"]) for item in drift], [(5, "bad")])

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
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(column(report, "c")["max"], 8)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("name,age,name, age\nx,1,y,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "name", "positions": [1, 3]},
                {"line": 1, "name": "age", "positions": [2, 4]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n4,n/a\n"
        report = profile_csv(text)
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75}],
        )
        strict = profile_csv(text, high_null_threshold=0.8)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\nsoon\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual((day["type"], day["min"], day["max"]), (ISO_DATE, "2023-12-31", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 5, "column": 1, "name": "day", "value": "soon", "expected": ISO_DATE, "actual": STRING}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["column_count"], 2)
        self.assertEqual(column(header_only, "a")["type"], STRING)
        self.assertEqual(column(header_only, "a")["null_rate"], 0.0)
        self.assertEqual(header_only["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(column(report, "b")["type"], INT)

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,when,flag\n1,2024-01-01,true\n2,,maybe\n3,2024-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(
            [col["name"] for col in json.loads(first)["columns"]], ["id", "when", "flag"]
        )


if __name__ == "__main__":
    unittest.main()
