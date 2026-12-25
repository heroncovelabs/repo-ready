import json
import unittest

from repo_ready.csv_profiler_d25o4_078 import profile_csv


def _column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,False,2023-12-31,alice\n"
            "2,-0.25,TRUE,2024-01-15,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [col["type"] for col in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-0.25, 2.0))
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(_column(report, "name")["min"], "alice")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_and_invalid_calendar_dates(self) -> None:
        text = "d\n2024-02-29\n2023-01-01\n2024-12-31\n"
        col = profile_csv(text)["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-01-01", "2024-12-31"))

        report = profile_csv("d\n2024-01-01\n2023-02-30\n2024-01-02\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 3,
                    "index": 0,
                    "column": "d",
                    "value": "2023-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,7\n5,e\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "string")
        self.assertEqual(qty["type_counts"], {"int": 4, "string": 1})
        self.assertEqual(qty["min"], "1")
        self.assertEqual(qty["max"], "many")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(d["line"], d["column"], d["expected"], d["actual"]) for d in drift],
            [(4, "qty", "int", "string"), (5, "label", "string", "int")],
        )

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        col = report["columns"][0]
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.0, 3.0))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_nulls_and_distinct_counts(self) -> None:
        text = "a,b\n1,\n1,NULL\n2,n/a\n,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 0.75}],
        )
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.8)["anomalies"]["high_null_columns"], []
        )

    def test_all_null_column_has_no_type(self) -> None:
        col = profile_csv("a\n\nNULL\n")["columns"][0]
        self.assertEqual(col["type"], None)
        self.assertEqual((col["min"], col["max"]), (None, None))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_quoted_newlines_and_blank_lines(self) -> None:
        text = 'a,b\n"multi\nline",1\n\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 5, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "indices": [0, 2], "line": 1},
                {"name": "name", "indices": [1, 3], "line": 1},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])


class TestReportShape(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["null_rate"] for col in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_delimiter_and_strips_bom(self) -> None:
        report = profile_csv("\N{BYTE ORDER MARK}a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter=",")["column_count"], 1)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,x,2024-01-01\n2,,bad\n3,y\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual([col["name"] for col in json.loads(first)["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
