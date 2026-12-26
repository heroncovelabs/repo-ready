import json
import unittest

from repo_ready.csv_profiler_d26o7c_003 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _anomalies(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,carol\n"
            "1,-2,False,2023-12-31,alice\n"
            "2,1e3,TRUE,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([column["type"] for column in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (-2.0, 1000.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual((_column(report, "name")["min"], _column(report, "name")["max"]), ("alice", "carol"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_and_invalid_dates(self) -> None:
        text = "d\n2024-03-01\n2023-01-09\n2024-02-30\n2022-11-11\n"
        report = profile_csv(text)
        column = _column(report, "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2022-11-11", "2024-03-01"))
        drift = _anomalies(report, "type_drift")
        self.assertEqual([(item["line"], item["column"]) for item in drift], [(4, "d")])
        self.assertIn("string", drift[0]["message"])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,7\n2.5,d\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.0))
        self.assertEqual(qty["distinct_count"], 5)
        self.assertEqual(_column(report, "label")["type"], "string")
        drift = _anomalies(report, "type_drift")
        self.assertEqual([(item["line"], item["column_index"]) for item in drift], [(4, 0)])

    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,x\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(_column(report, "a")["null_count"], 1)
        self.assertEqual(_column(report, "a")["null_rate"], 0.25)
        self.assertEqual(_column(report, "b")["null_rate"], 0.75)
        self.assertEqual(_column(report, "b")["distinct_count"], 1)
        high = _anomalies(report, "high_null")
        self.assertEqual([(item["column"], item["line"]) for item in high], [("b", None)])

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        column = _column(report, "b")
        self.assertEqual(column["type"], "string")
        self.assertEqual((column["min"], column["max"], column["null_rate"]), (None, None, 1.0))


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual([item["line"] for item in ragged], [4, 5])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(_column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 4)

    def test_multiline_quoted_field_uses_start_line(self) -> None:
        text = 'id,note\n1,"line one\nline two"\n2,x,extra\n'
        report = profile_csv(text)
        self.assertEqual([item["line"] for item in _anomalies(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id,name\n1,a,2,b\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        duplicates = _anomalies(report, "duplicate_header")
        self.assertEqual(
            [(item["line"], item["column_index"], item["column"]) for item in duplicates],
            [(2, 2, "id"), (2, 3, "name")],
        )
        self.assertEqual(len(report["columns"]), 4)
        self.assertEqual(report["columns"][2]["min"], 2)


class TestReportShape(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([column["null_rate"] for column in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_column(report, "a")["type"], "int")

    def test_explicit_delimiter_and_crlf(self) -> None:
        report = profile_csv("a|b\r\n1|2\r\n3\r\n", delimiter="|")
        self.assertEqual([item["line"] for item in _anomalies(report, "ragged_row")], [3])

    def test_anomalies_are_sorted_and_json_serializable(self) -> None:
        text = "x,x\n1,\nz,\n3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(
            [(item["kind"], item["line"]) for item in first["anomalies"]],
            [
                ("duplicate_header", 1),
                ("type_drift", 3),
                ("ragged_row", 4),
                ("high_null", None),
            ],
        )

    def test_malformed_csv_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv('a,b\n1,"unterminated\n', delimiter=",")


if __name__ == "__main__":
    unittest.main()
