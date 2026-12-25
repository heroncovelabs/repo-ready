import json
import unittest

from repo_ready.csv_profiler_d25o5_090 import classify_value, profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_non_finite_and_invalid_dates_are_strings(self) -> None:
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertEqual(classify_value("2023-02-30"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,9.5,true,apple\n"
            "2,10,false,banana\n"
            "3,7.25,TRUE,cherry\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [column["name"] for column in report["columns"]],
            ["id", "price", "active", "name"],
        )
        self.assertEqual(
            [column["type"] for column in report["columns"]],
            ["int", "float", "bool", "string"],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_column(report, "id")["min"], 1)
        self.assertEqual(_column(report, "id")["max"], 3)
        self.assertEqual(_column(report, "price")["min"], 7.25)
        self.assertEqual(_column(report, "price")["max"], 10.0)
        self.assertEqual(_column(report, "active")["min"], False)
        self.assertEqual(_column(report, "active")["max"], True)
        self.assertEqual(_column(report, "name")["min"], "apple")
        self.assertEqual(_column(report, "name")["distinct_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_reports_exact_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\noops,c\n4,d\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "index": 1,
                    "name": "qty",
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                }
            ],
        )

    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n,y\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (2, 0.5))
        self.assertEqual(a["distinct_count"], 3)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 2, "name": "b", "null_rate": 0.5}],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'id,note\n1,"two\nlines"\nx,ok\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [1, 3]},
                {"name": "name", "line": 1, "columns": [2, 4]},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(
                all(items == [] for items in report["anomalies"].values())
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "index": 1,
                "name": "a",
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
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["min"], "2023-12-31")
        self.assertEqual(day["max"], "2024-03-01")
        self.assertEqual(
            [drift["line"] for drift in report["anomalies"]["type_drift"]], [5]
        )

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,2,2024-01-01\nx,,\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
