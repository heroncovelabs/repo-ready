import json
import unittest

from repo_ready.csv_profiler_d25o3_103 import classify, profile_csv


def _kinds(report):
    return [(item["kind"], item["line"], item["column"]) for item in report["anomalies"]]


class TestClassify(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e-3": "float",
            "True": "bool",
            "no": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "hello": "string",
            "": "null",
            " NA ": "null",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify(value), expected)


class TestProfileCsv(unittest.TestCase):
    def test_types_bounds_and_column_order(self) -> None:
        text = (
            "id,price,active,when,name\n"
            "3,1.5,true,2024-01-05,bob\n"
            "1,2,false,2023-12-31,alice\n"
            "2,10.25,yes,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])
        columns = report["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "when", "name"])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (1.5, 10.25))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("alice", "bob"))
        self.assertEqual(columns[4]["distinct_count"], 2)
        self.assertEqual(columns[0]["null_rate"], 0.0)

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n,label\n1,a\n2,b\noops,c\n4,7\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "int")
        self.assertEqual((column["min"], column["max"]), (1, 4))
        self.assertEqual(report["columns"][1]["type"], "string")
        self.assertEqual(_kinds(report), [("type_drift", 4, 1)])

    def test_no_majority_is_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows_and_missing_cells_are_null(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("ragged_row", 3, None), ("ragged_row", 5, None)])
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual(report["row_count"], 3)

    def test_multiline_quoted_field_keeps_physical_lines(self) -> None:
        text = 'a,b\n1,"two\nlines"\n5\n'
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("ragged_row", 4, None)])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name\n1,a,2,b\n")
        self.assertEqual(_kinds(report), [("duplicate_header", 1, 3), ("duplicate_header", 1, 4)])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][1]["null_rate"], 0.666667)
        self.assertEqual(_kinds(report), [("high_null", 1, 2)])
        self.assertEqual(profile_csv(text, high_null_threshold=0.7)["anomalies"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_with_invalid_date_drift(self) -> None:
        text = "\nday\n2024-01-01\n2024-02-30\n2023-06-15\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-06-15", "2024-01-01"))
        self.assertEqual(_kinds(report), [("type_drift", 4, 1)])

    def test_semicolon_dialect_and_crlf(self) -> None:
        report = profile_csv("a;b\r\n1;2\r\n3;4\r\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_json(self) -> None:
        text = "x,x\n1,2\n3\nfoo,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
