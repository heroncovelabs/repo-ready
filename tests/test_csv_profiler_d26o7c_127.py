import json
import unittest

from repo_ready.csv_profiler_d26o7c_127 import profile_csv


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    TEXT = (
        "id,price,active,start,name\n"
        "1,1.5,true,2024-01-02,alpha\n"
        "2,2,false,2024-02-29,beta\n"
        ",3.25,TRUE,2023-12-31,\n"
    )

    def test_column_types_and_bounds(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "start", "name"])

        ident = column(report, "id")
        self.assertEqual(ident["type"], "int")
        self.assertEqual((ident["min"], ident["max"]), (1, 2))
        self.assertEqual(ident["null_count"], 1)
        self.assertEqual(ident["null_rate"], 0.333333)
        self.assertEqual(ident["distinct_count"], 2)

        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 3.25))
        self.assertEqual(price["null_count"], 0)
        self.assertEqual(price["distinct_count"], 3)

        active = column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertIsNone(active["min"])
        self.assertIsNone(active["max"])
        self.assertEqual(active["distinct_count"], 3)

        start = column(report, "start")
        self.assertEqual(start["type"], "iso_date")
        self.assertEqual((start["min"], start["max"]), ("2023-12-31", "2024-02-29"))

        name = column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual((name["min"], name["max"]), ("alpha", "beta"))
        self.assertEqual(name["null_count"], 1)

    def test_no_anomalies_for_clean_mixed_file(self) -> None:
        self.assertEqual(profile_csv(self.TEXT)["anomalies"], [])

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("v\n1\n2.5\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_reports_exact_line(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        n = column(report, "n")
        self.assertEqual(n["type"], "int")
        self.assertEqual((n["min"], n["max"]), (1, 3))
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "detail": "column 'n' expected int, got string value 'x'",
                }
            ],
        )


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_are_reported_with_lines(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "detail": "expected 2 fields, got 1"},
                {"kind": "ragged_row", "line": 4, "detail": "expected 2 fields, got 3"},
            ],
        )

    def test_blank_lines_are_skipped(self) -> None:
        report = profile_csv("a,b\n1,2\n\n3,4\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_line_one(self) -> None:
        report = profile_csv("a,b,a\n1,2,3\n")
        self.assertEqual(report["column_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "a"])
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "detail": "column 3 repeats header 'a' first seen in column 1",
                }
            ],
        )


class TestNullsAndThreshold(unittest.TestCase):
    def test_high_null_column_flagged_without_line(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n")
        a = column(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.666667)
        self.assertEqual(column(report, "b")["null_rate"], 0.333333)
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "high_null_column",
                    "line": None,
                    "detail": "column 'a' null rate 0.666667 exceeds 0.5",
                }
            ],
        )

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n", high_null_threshold=0.7)
        self.assertEqual(report["anomalies"], [])

    def test_invalid_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold=True)

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]


class TestIsoDates(unittest.TestCase):
    def test_invalid_calendar_date_is_string_and_drifts(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        d = column(report, "d")
        # One iso_date and one string: the tie goes to iso_date (earlier in order).
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 2,
                    "detail": "column 'd' expected iso_date, got string value '2024-02-30'",
                }
            ],
        )

    def test_leap_day_is_valid(self) -> None:
        self.assertEqual(column(profile_csv("d\n2024-02-29\n"), "d")["type"], "iso_date")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only_columns_are_empty(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = column(report, "a")
        self.assertEqual(a["type"], "empty")
        self.assertEqual(a["null_count"], 0)
        self.assertEqual(a["null_rate"], 0.0)
        self.assertEqual(a["distinct_count"], 0)
        self.assertIsNone(a["min"])
        self.assertIsNone(a["max"])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_dialect(self) -> None:
        dialect = profile_csv("a;b\n1;2\n")["dialect"]
        self.assertEqual(dialect["delimiter"], ";")
        self.assertEqual(dialect["delimiter_name"], "semicolon")
        self.assertEqual(dialect["line_terminator"], "lf")

    def test_crlf_terminator(self) -> None:
        self.assertEqual(profile_csv("a,b\r\n1,2\r\n")["dialect"]["line_terminator"], "crlf")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "id,when\n1,2024-01-01\nx,2024-01-02\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
