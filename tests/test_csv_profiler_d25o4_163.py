import json
import unittest

from repo_ready.csv_profiler_d25o4_163 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-30"), "string")
        self.assertEqual(classify_value("hello"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,price,active,label\n1,2.5,true,b\n2,3,false,a\n3,10.25,true,c\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "label"])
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
        price = _column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 2.5, 10.25))
        active = _column(report, "active")
        self.assertEqual((active["type"], active["distinct_count"]), ("bool", 2))
        label = _column(report, "label")
        self.assertEqual((label["type"], label["min"], label["max"]), ("string", "a", "c"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_type_drift_line_numbers(self) -> None:
        text = "n,s\n1,x\n2,y\noops,z\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "column": 1, "name": "n", "expected": "int", "actual": "string", "value": "oops"},
                {"line": 5, "column": 2, "name": "s", "expected": "string", "actual": "int", "value": "5"},
            ],
        )
        self.assertEqual(_column(report, "n")["max"], 4)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_field_uses_record_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\nz\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "columns": [1, 3]},
                {"line": 1, "name": "name", "columns": [2, 4]},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,null\n"
        report = profile_csv(text)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(items == [] for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            _column(report, "a"),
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

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-01-15\nnot-a-date\n"
        report = profile_csv(text)
        when = _column(report, "when")
        self.assertEqual((when["type"], when["min"], when["max"]), ("iso_date", "2023-12-31", "2024-03-01"))
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 5)

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(report["header"], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,true\n2.5,,false\nz,2024-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
