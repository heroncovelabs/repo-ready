import json
import unittest

from repo_ready.csv_profiler_d26o7c_190 import COLUMN_TYPES, profile_csv_text


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[str]:
    return [a["kind"] for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,seen,label\n"
            "1,2.5,true,2024-01-02,alpha\n"
            "2,3,false,2024-02-29,beta\n"
            "3,,yes,2023-12-31,alpha\n"
        )
        report = profile_csv_text(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("seen", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_bounds_and_distinct_counts(self) -> None:
        text = "id,price,seen,label\n3,2.5,2024-03-01,b\n1,10,2023-01-15,a\n2,,2024-01-01,b\n"
        report = profile_csv_text(text)
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (2.5, 10.0))
        self.assertEqual(
            (column(report, "seen")["min"], column(report, "seen")["max"]),
            ("2023-01-15", "2024-03-01"),
        )
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(column(report, "label")["min"], "a")
        self.assertEqual(column(report, "label")["max"], "b")

    def test_null_rate_and_null_tokens(self) -> None:
        text = "a,b\n1,NA\n,x\nnull,\n4,y\n"
        report = profile_csv_text(text)
        a = column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"]), (2, 0.5))
        self.assertEqual(a["type"], "int")
        self.assertEqual((a["min"], a["max"]), (1, 4))
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (2, 0.5))
        self.assertEqual(b["type"], "string")

    def test_bool_column_has_no_bounds(self) -> None:
        report = profile_csv_text("flag\ntrue\nfalse\n")
        self.assertEqual(column(report, "flag")["type"], "bool")
        self.assertIsNone(column(report, "flag")["min"])
        self.assertIsNone(column(report, "flag")["max"])

    def test_int_column_accepts_float_cells_as_float(self) -> None:
        report = profile_csv_text("n\n1\n2.5\n")
        self.assertEqual(column(report, "n")["type"], "float")
        self.assertEqual(report["anomalies"], [])

    def test_iso_date_requires_real_calendar_date(self) -> None:
        report = profile_csv_text("d\n2024-02-30\n2024-02-28\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_column_types_constant(self) -> None:
        self.assertEqual(COLUMN_TYPES, ("int", "float", "bool", "iso_date", "string"))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv_text(text)
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "a")["null_count"], 0)

    def test_multiline_quoted_field_keeps_line_numbers(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv_text(text)
        self.assertEqual(
            report["anomalies"],
            [{"kind": "ragged_row", "line": 4, "expected": 2, "actual": 1}],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv_text("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "column": "id",
                    "first_index": 0,
                    "index": 2,
                }
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_high_null_column(self) -> None:
        report = profile_csv_text("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "high_null", "line": 1, "column": "b", "null_rate": 0.6667}],
        )

    def test_null_rate_exactly_half_is_not_high(self) -> None:
        report = profile_csv_text("a,b\n1,\n2,x\n")
        self.assertNotIn("high_null", kinds(report))

    def test_type_drift_reports_exact_line(self) -> None:
        text = "id,score\n1,10\n2,11\n3,oops\n4,12\n"
        report = profile_csv_text(text)
        self.assertEqual(column(report, "score")["type"], "string")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "score",
                    "expected": "int",
                    "actual": "string",
                }
            ],
        )

    def test_int_cell_in_float_column_is_not_drift(self) -> None:
        report = profile_csv_text("v\n1.5\n2\n")
        self.assertEqual(report["anomalies"], [])


class TestDialectAndEmpty(unittest.TestCase):
    def test_semicolon_delimiter_detected(self) -> None:
        report = profile_csv_text("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_tab_and_crlf_dialect(self) -> None:
        report = profile_csv_text("a\tb\r\n1\t2\r\n")
        self.assertEqual(report["dialect"]["delimiter"], "\t")
        self.assertEqual(report["dialect"]["line_terminator"], "\r\n")
        self.assertEqual(report["dialect"]["quotechar"], '"')

    def test_empty_input(self) -> None:
        report = profile_csv_text("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["dialect"]["line_terminator"], "")

    def test_header_only(self) -> None:
        report = profile_csv_text("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["type"], "string")

    def test_blank_lines_are_skipped(self) -> None:
        report = profile_csv_text("a,b\n\n1,2\n\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["anomalies"], [])

    def test_non_string_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv_text(None)  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_json_serializable_and_stable(self) -> None:
        text = "id,d,id\n1,2024-01-01,x\n2,bad,y\n"
        first = profile_csv_text(text)
        second = profile_csv_text(text)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)


if __name__ == "__main__":
    unittest.main()
