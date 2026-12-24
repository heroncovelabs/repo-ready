import json
import unittest

from repo_ready.csv_profiler_m23_b09 import classify_value, profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("-12"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e-3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "NA", "n/a", "null", "None"):
            self.assertIsNone(classify_value(value))


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-05,bob\n"
            "2,3,false,2023-12-31,amy\n"
            "3,10.25,TRUE,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (2.5, 10.25))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(_column(report, "name")["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_bounds_are_chronological(self) -> None:
        report = profile_csv("when\n2024-10-01\n2024-02-09\n2023-12-31\n")
        column = _column(report, "when")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-10-01"))

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(_column(report, "label")["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 4, "index": 0, "column": "qty", "expected": "int", "actual": "string", "value": "many"},
                {"line": 5, "index": 1, "column": "label", "expected": "string", "actual": "int", "value": "7"},
            ],
        )

    def test_int_and_float_mix_widens_to_float(self) -> None:
        column = _column(profile_csv("x\n1\n2.5\n-3\n"), "x")
        self.assertEqual(column["type"], "float")
        self.assertEqual((column["min"], column["max"]), (-3.0, 2.5))

    def test_ragged_rows_with_blank_lines_and_multiline_fields(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",6,7,8\n9,10,11\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 2, "name": "id", "indexes": [0, 2]}, {"line": 2, "name": "name", "indexes": [1, 3]}],
        )
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,4\n4,null\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(_column(report, "b")["null_rate"], 0.75)
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "column": "b", "null_rate": 0.75, "lines": [2, 3, 5]}],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "index": 0,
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

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_column(report, "b")["type"], "string")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a\n", high_null_threshold=1.5)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,,bad\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
