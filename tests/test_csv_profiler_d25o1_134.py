import json
import unittest

from repo_ready.csv_profiler_d25o1_134 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class InferenceTests(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,city\n"
            "3,1.5,true,2024-01-31,Oslo\n"
            "1,2,False,2023-12-01,Bergen\n"
            "2,-0.25,TRUE,2024-02-29,Oslo\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (-0.25, 2.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "city")["distinct_count"], 2)
        self.assertEqual((column(report, "city")["min"], column(report, "city")["max"]), ("Bergen", "Oslo"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "d\n2024-03-01\n2020-02-29\n2021-12-31\n"
        col = profile_csv(text)["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2020-02-29", "2024-03-01"))

    def test_invalid_calendar_date_is_string_and_drifts(self) -> None:
        report = profile_csv("d\n2024-01-01\n2023-02-29\n2024-05-05\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(drift, [
            {"line": 3, "column": 0, "name": "d", "expected": "iso_date", "actual": "string", "value": "2023-02-29"}
        ])

    def test_mixed_int_and_float_is_float(self) -> None:
        col = profile_csv("x\n1\n2.5\n3\n")["columns"][0]
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.0, 3.0))

    def test_null_tokens_and_rates(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\nnull,x\n4,n/a\n")
        a, b = report["columns"]
        self.assertEqual((a["type"], a["null_count"], a["null_rate"]), ("int", 1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))

    def test_all_null_column(self) -> None:
        col = profile_csv("a,b\n1,\n2,\n")["columns"][1]
        self.assertEqual((col["type"], col["min"], col["max"], col["null_rate"]), ("string", None, None, 1.0))


class AnomalyTests(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n,flag\n1,true\n2,yes\nabc,false\n4,true\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "string")
        self.assertEqual(column(report, "flag")["type"], "string")
        drift = [(d["line"], d["name"], d["expected"], d["actual"]) for d in report["anomalies"]["type_drift"]]
        self.assertEqual(drift, [(3, "flag", "bool", "string"), (4, "n", "int", "string")])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [
            {"line": 3, "expected": 3, "actual": 2},
            {"line": 4, "expected": 3, "actual": 4},
        ])
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_blank_lines_and_multiline_fields(self) -> None:
        text = 'a,b\n\n1,"two\nlines"\n\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 6, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [
            {"name": "id", "columns": [0, 2], "line": 1},
            {"name": "name", "columns": [1, 3], "line": 1},
        ])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n3,\n", high_null_threshold=0.5)
        self.assertEqual(report["anomalies"]["high_null_columns"], [
            {"column": 1, "name": "b", "null_rate": 0.666667, "lines": [2, 4]}
        ])


class EdgeCaseTests(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,2024-01-01,x\n2.5,,y\nq,2024-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in profile_csv(text)["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
