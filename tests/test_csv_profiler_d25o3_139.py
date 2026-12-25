import json
import unittest

from repo_ready.csv_profiler_d25o3_139 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestColumnTypes(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,False,2023-12-31,alpha\n"
            "2,-0.5,TRUE,2024-01-15,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(_column(report, "score")["min"], -0.5)
        self.assertEqual(_column(report, "score")["max"], 2.0)
        self.assertEqual(_column(report, "active")["min"], False)
        self.assertEqual(_column(report, "active")["max"], True)
        self.assertEqual(_column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_require_real_calendar_days(self) -> None:
        report = profile_csv("day\n2024-01-01\n2023-02-29\n2024-03-10\n")
        day = _column(report, "day")
        self.assertEqual(day["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "column": "day",
                    "position": 1,
                    "line": 3,
                    "value": "2023-02-29",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_iso_date_bounds_are_chronological(self) -> None:
        report = profile_csv("day\n2024-11-05\n2023-01-20\n2024-02-01\n")
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-20", "2024-11-05"))

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2.5,b\nmany,c\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "string")
        self.assertEqual(_column(report, "qty")["min"], "1")
        self.assertEqual(_column(report, "qty")["max"], "many")
        self.assertEqual(
            [(d["column"], d["line"], d["expected"], d["actual"]) for d in report["anomalies"]["type_drift"]],
            [("qty", 4, "float", "string"), ("note", 5, "string", "int")],
        )

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,x\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(_column(report, "a")["null_count"], 1)
        self.assertEqual(_column(report, "a")["null_rate"], 0.25)
        self.assertEqual(_column(report, "b")["null_rate"], 0.75)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.75, "lines": [2, 3, 4]}],
        )

    def test_all_null_column_has_no_bounds(self) -> None:
        column = _column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(column["type"], "string")
        self.assertEqual((column["min"], column["max"], column["distinct_count"]), (None, None, 0))


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_use_start_lines(self) -> None:
        text = 'a,b\n1,2\n3\n"multi\nline",4\n5,6,7\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 6, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "b")["null_count"], 1)

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        report = profile_csv("\na,b\n\n1,x\n2\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,extra\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "positions": [1, 3]},
                {"name": "name", "line": 1, "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])


class TestReportShape(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(value == [] for value in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])

    def test_sniffs_and_accepts_delimiters(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"], {"delimiter": ";"})
        self.assertEqual(len(profile_csv(text, delimiter=",")["columns"]), 1)

    def test_report_is_deterministic_json(self) -> None:
        text = "z,a,m\n1,2024-01-01,x\n,true,y\n3\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
