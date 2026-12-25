import json
import unittest

from repo_ready.csv_profiler_d24e1_145 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,False,2023-12-01,alpha\n"
            "2,-0.25,TRUE,2024-01-15,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (column(report, "price")["min"], column(report, "price")["max"]), (-0.25, 2.0)
        )
        self.assertEqual(
            (column(report, "active")["min"], column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_bounds_and_invalid_dates(self) -> None:
        text = "day\n2024-03-10\n2023-11-05\n2024-13-01\n2024-01-20\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-05", "2024-03-10"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "day",
                    "index": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-13-01",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "age,code\n31,a1\n27,7\nunknown,b2\n45,c3\n3.5,d4\n"
        report = profile_csv(text)
        age = column(report, "age")
        self.assertEqual(age["type"], "float")
        self.assertEqual((age["min"], age["max"]), (3.5, 45.0))
        self.assertEqual(column(report, "code")["type"], "string")
        self.assertEqual(
            [(d["line"], d["column"], d["actual"]) for d in report["anomalies"]["type_drift"]],
            [(4, "age", "string")],
        )

    def test_no_majority_falls_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n2\ny\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestNulls(unittest.TestCase):
    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,x\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["null_count"], 1)
        self.assertEqual(column(report, "a")["null_rate"], 0.25)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)
        self.assertEqual(column(report, "b")["distinct_count"], 1)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 2, "null_rate": 0.75}],
        )

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a\n1\n\n,\n", null_threshold=0.9)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_lines(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id,name,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "columns": [1, 3]},
                {"line": 2, "name": "name", "columns": [2, 4]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])


class TestDialectAndEmptyInputs(unittest.TestCase):
    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], "int")

    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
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

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n1,2024-01-01,true\n2,x,\n3\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([col["name"] for col in json.loads(first)["columns"]], ["z", "a", "a"])


if __name__ == "__main__":
    unittest.main()
