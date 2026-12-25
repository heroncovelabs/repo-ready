import json
import unittest

from repo_ready.csv_profiler_d25o6a_051 import (
    BOOL,
    FLOAT,
    INT,
    ISO_DATE,
    STRING,
    infer_value_type,
    profile_csv,
)


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("-42"), INT)
        self.assertEqual(infer_value_type("3.5"), FLOAT)
        self.assertEqual(infer_value_type("1e3"), FLOAT)
        self.assertEqual(infer_value_type("TRUE"), BOOL)
        self.assertEqual(infer_value_type("no"), BOOL)
        self.assertEqual(infer_value_type("2024-02-29"), ISO_DATE)
        self.assertEqual(infer_value_type("hello"), STRING)

    def test_invalid_calendar_date_is_string(self) -> None:
        self.assertEqual(infer_value_type("2023-02-29"), STRING)
        self.assertEqual(infer_value_type("2023-13-01"), STRING)


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,price,active,name\n1,2.5,true,bob\n2,3,false,alice\n3,,yes,carol\n"
        report = profile_csv(text)

        self.assertEqual([col["name"] for col in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            column(report, "id"),
            {
                "name": "id",
                "position": 1,
                "type": INT,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = column(report, "price")
        self.assertEqual(price["type"], FLOAT)
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        active = column(report, "active")
        self.assertEqual(active["type"], BOOL)
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual(name["type"], STRING)
        self.assertEqual((name["min"], name["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-03-01\n"
        col = column(profile_csv(text), "when")
        self.assertEqual(col["type"], ISO_DATE)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "day,count\n2024-01-01,1\n2024-01-02,two\nlater,3\n2024-01-04,4\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "day")["type"], ISO_DATE)
        self.assertEqual(column(report, "count")["type"], INT)
        self.assertEqual(column(report, "count")["max"], 4)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": "count", "position": 2, "expected": INT, "actual": STRING, "value": "two"},
                {"line": 4, "column": "day", "position": 1, "expected": ISO_DATE, "actual": STRING, "value": "later"},
            ],
        )

    def test_null_tokens_and_high_null_columns(self) -> None:
        text = "a,b\n1,NA\n2,\n3,null\n4,x\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.75}],
        )
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_all_null_column(self) -> None:
        col = column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual((col["type"], col["min"], col["max"], col["distinct_count"]), (STRING, None, None, 0))


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(column(report, "c")["max"], 8)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'a,b\n1,"multi\nline"\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "positions": [1, 3], "line": 1},
                {"name": "name", "positions": [2, 4], "line": 1},
            ],
        )
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_header_after_leading_blank_lines(self) -> None:
        report = profile_csv("\n\na,a\n1,x\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(report["anomalies"]["duplicate_headers"][0]["line"], 3)


class TestEmptyAndDialect(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "   \n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2.5\n3;4.5\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["type"], FLOAT)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "z,a,a\n1,2024-01-01,x\n2.5,,y\nq,2024-01-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([col["name"] for col in json.loads(first)["columns"]], ["z", "a", "a"])


if __name__ == "__main__":
    unittest.main()
