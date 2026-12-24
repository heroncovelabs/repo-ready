import json
import unittest

from repo_ready.csv_profiler_m23_d09 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-31,bob\n"
            "2,3,FALSE,2023-12-01,alice\n"
            "3,-1.25,true,2024-02-29,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (-1.25, 3.0))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "active")["distinct_count"], 2)
        self.assertEqual(column(report, "price")["distinct_count"], 3)
        self.assertEqual(column(report, "name")["min"], "alice")
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-03-01\n2020-02-29\n2022-11-15\n")
        joined = column(report, "d")
        self.assertEqual(joined["type"], "iso_date")
        self.assertEqual((joined["min"], joined["max"]), ("2020-02-29", "2024-03-01"))

    def test_invalid_calendar_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_mixed_types_report_type_drift(self) -> None:
        text = "n,label\n1,a\n2,b\nabc,c\n4,d\n2024-01-01,e\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "string")
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(item["line"], item["column"], item["expected"], item["actual"]) for item in drift],
            [(4, "n", "int", "string"), (6, "n", "int", "iso_date")],
        )

    def test_int_in_float_column_is_not_drift(self) -> None:
        report = profile_csv("x\n1.5\n2\n3.5\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_null_rates_and_high_null(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "b")["null_count"], 3)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)
        self.assertEqual(column(report, "b")["distinct_count"], 1)
        high = kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertEqual(high[0]["line"], 1)
        self.assertEqual(high[0]["null_lines"], [2, 3, 4])

    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(item["line"], item["expected_fields"], item["actual_fields"]) for item in ragged],
            [(3, 3, 2), (5, 3, 4)],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_line_numbers(self) -> None:
        text = 'a,b\n1,"line one\nline two"\n2\n'
        report = profile_csv(text)
        self.assertEqual([item["line"] for item in kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name\n1,a,2,b\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(item["line"], item["column"], item["index"], item["first_index"]) for item in dupes],
            [(1, "id", 2, 0), (1, "name", 3, 1)],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertIsNone(column(report, "a")["min"])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n1,,x\n2.5,2024-01-01\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([col["name"] for col in report["columns"]], ["z", "a", "a"])
        lines = [item["line"] for item in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
