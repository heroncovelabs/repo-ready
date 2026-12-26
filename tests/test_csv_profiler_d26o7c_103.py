import json
import unittest

from repo_ready.csv_profiler_d26o7c_103 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = "id,price,active,joined,label\n1,2.5,true,2024-01-31,b\n3,10,FALSE,2023-12-01,a\n2,,true,,a\n"
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "joined", "label"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (2.5, 10.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(_column(report, "label")["distinct_count"], 2)
        self.assertEqual(_column(report, "price")["null_count"], 1)
        self.assertEqual(_column(report, "price")["null_rate"], 0.333333)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-02-29\n2023-02-29\n2021-07-04\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2021-07-04", "2024-02-29"))
        self.assertEqual(day["type_counts"], {"iso_date": 2, "string": 1})
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 3, "column": 0, "name": "day", "value": "2023-02-29", "expected": "iso_date", "actual": "string"}],
        )

    def test_mixed_types_report_drift_rows(self) -> None:
        text = "n,s\n1,x\n2,y\nabc,z\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "int")
        self.assertEqual(_column(report, "n")["type_counts"], {"int": 3, "string": 1})
        self.assertEqual(_column(report, "n")["max"], 4)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["name"], d["actual"]) for d in drift], [(4, "n", "string"), (5, "s", "int")])

    def test_ints_and_floats_merge_to_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n-3e2\n")
        x = _column(report, "x")
        self.assertEqual(x["type"], "float")
        self.assertEqual((x["min"], x["max"]), (-300.0, 2.5))
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 3, "actual": 2}, {"line": 5, "expected": 3, "actual": 4}],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_field_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\nz\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name, id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "line": 1, "columns": [0, 2]}, {"name": "name", "line": 1, "columns": [1, 3]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,n/a\n4,9\n"
        report = profile_csv(text, high_null_threshold=0.5)
        self.assertEqual(report["anomalies"]["high_null_columns"], [{"column": 1, "name": "b", "null_rate": 0.75}])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_column(report, "a")["type"], "string")
        self.assertEqual(_column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(_column(report, "a")["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(report["header"], ["a", "b", "c"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["header"], ["a", "b"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x,2024-01-01\nfoo,,\n2\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
