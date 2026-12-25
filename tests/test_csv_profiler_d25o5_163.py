import json
import unittest

from repo_ready.csv_profiler_d25o5_163 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-01-31,beta\n"
            "1,2,false,2023-12-01,alpha\n"
            "2,-0.25,TRUE,2024-02-29,gamma\n"
        )
        report = profile_csv(text)

        self.assertEqual(
            [column["type"] for column in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        id_column = _column(report, "id")
        self.assertEqual((id_column["min"], id_column["max"]), (1, 3))
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-0.25, 2.0))
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(active["distinct_count"], 3)
        label = _column(report, "label")
        self.assertEqual((label["min"], label["max"]), ("alpha", "gamma"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_reject_invalid_calendar_dates(self) -> None:
        text = "day\n2024-02-29\n2023-02-29\n2024-03-01\n"
        report = profile_csv(text)

        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2024-02-29", "2024-03-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "column": "day",
                    "index": 0,
                    "value": "2023-02-29",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_with_line_numbers(self) -> None:
        text = "qty,note\n1,a\n2.5,b\nmany,c\n4,7\n"
        report = profile_csv(text)

        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual(
            qty["type_counts"],
            {"int": 2, "float": 1, "bool": 0, "iso_date": 0, "string": 1},
        )
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.0))
        self.assertEqual(_column(report, "note")["type"], "string")
        drift = [
            (item["line"], item["column"], item["actual"])
            for item in report["anomalies"]["type_drift"]
        ]
        self.assertEqual(drift, [(4, "qty", "string"), (5, "note", "int")])

    def test_nulls_and_distinct_counts(self) -> None:
        text = "a,b\n1,\nNULL,x\n1,\n,x\n"
        report = profile_csv(text)

        a = _column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (2, 0.5, 1))
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (2, 0.5))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")

        b = _column(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"]), ("string", None, None))


class TestAnomalies(unittest.TestCase):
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

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id\n1,x,2\n")

        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"line": 2, "name": "id", "indexes": [0, 2]}],
        )
        self.assertEqual(report["header_line"], 2)
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,n/a\n3,ok\n"
        report = profile_csv(text)

        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.666667, "lines": [2, 3]}],
        )
        strict = profile_csv(text, high_null_threshold=0.7)
        self.assertEqual(strict["anomalies"]["high_null_columns"], [])

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'a,b\n"line one\nline two",1\nx,oops\n'
        report = profile_csv(text)

        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)
        self.assertEqual(report["row_count"], 2)


class TestDialectAndOutput(unittest.TestCase):
    def test_detects_semicolon_and_tab_delimiters(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1,5\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["column_count"], 2)

    def test_empty_inputs(self) -> None:
        for text in ("", "   \n\n", "\N{BYTE ORDER MARK}"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual([column["null_rate"] for column in report["columns"]], [0.0, 0.0])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "\N{BYTE ORDER MARK}b,a,b\n1,2024-01-01,x\n,true\n3,2024-01-02,y,z\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)

        self.assertEqual(first, second)
        self.assertEqual(
            [column["name"] for column in json.loads(first)["columns"]],
            ["b", "a", "b"],
        )


if __name__ == "__main__":
    unittest.main()
