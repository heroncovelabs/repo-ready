import json
import unittest

from repo_ready.csv_profiler_d27o9a_178 import HIGH_NULL_RATE, profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[str, int]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestColumnTypes(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,flag,when,label\n10,1.5,true,2024-01-05,alpha\n9,2.25,no,2023-12-31,beta\n-2,3,yes,2024-02-29,alpha\n"
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "flag", "when", "label"])
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (-2, 10))
        self.assertEqual(column(report, "score")["type"], "float")
        self.assertEqual((column(report, "score")["min"], column(report, "score")["max"]), (1.5, 3.0))
        self.assertEqual(column(report, "flag")["type"], "bool")
        self.assertEqual(column(report, "when")["type"], "iso_date")
        self.assertEqual((column(report, "when")["min"], column(report, "when")["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual(column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 3)

    def test_null_rate_and_distinct_count(self) -> None:
        text = "a,b\n1,\n1,x\n2,  \n"
        report = profile_csv(text)
        a = column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (0, 0.0, 2))
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (2, 0.6667, 1))
        self.assertEqual(b["type"], "string")

    def test_iso_date_is_strict(self) -> None:
        # 2024-02-30 has the ISO shape but is not a real date, so it is drift
        # against the iso_date column (one date vs one string: tie goes to iso_date).
        report = profile_csv("d\n2024-01-05\n2024-02-30\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", 3)])

    def test_bool_is_not_int_for_one_and_zero(self) -> None:
        report = profile_csv("v\n1\n0\n1\n")
        self.assertEqual(column(report, "v")["type"], "int")

    def test_all_null_column_is_empty_type(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), ("empty", None, None, 1.0))

    def test_header_only_has_no_rows(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(report["anomalies"], [])

    def test_blank_lines_are_skipped(self) -> None:
        report = profile_csv("a\n\n1\n\n2\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(column(report, "a")["null_count"], 0)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "expected 2 fields, got 1")
        self.assertEqual(report["row_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("a,b,a,a\n1,2,3,4\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1), ("duplicate_header", 1)])
        self.assertEqual(report["anomalies"][0]["detail"], "header name 'a' is repeated")

    def test_type_drift_reports_line_of_value(self) -> None:
        report = profile_csv("n\n1\n2\nx\n4\n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "column 'n' value 'x' is not int")

    def test_high_null_column_flagged_on_header_line(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(kinds(report), [("high_null_column", 1)])

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(kinds(profile_csv(text)), [("high_null_column", 1)])
        self.assertEqual(kinds(profile_csv(text, high_null_rate=0.5)), [("high_null_column", 1)])
        self.assertEqual(kinds(profile_csv(text, high_null_rate=0.51)), [])
        self.assertEqual(HIGH_NULL_RATE, 0.5)

    def test_anomalies_sorted_by_line(self) -> None:
        report = profile_csv("a,a\n1,2\n3\nx,y\n")
        lines = [a["line"] for a in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))


class TestDialect(unittest.TestCase):
    def test_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["max"], 4)

    def test_crlf_terminator(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n")
        self.assertEqual(report["dialect"]["line_terminator"], "\r\n")
        self.assertEqual(report["dialect"]["quotechar"], '"')

    def test_quoted_delimiter_stays_one_field(self) -> None:
        report = profile_csv('a,b\n"x,y",1\n')
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["anomalies"], [])


class TestValidationAndDeterminism(unittest.TestCase):
    def test_empty_inputs_raise(self) -> None:
        for bad in ("", "   \n\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]

    def test_invalid_rate_raises(self) -> None:
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_rate=bad)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_rate="0.5")  # type: ignore[arg-type]

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,x\n,y\n2,z,extra\n"
        first = profile_csv(text)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(first, profile_csv(text))


if __name__ == "__main__":
    unittest.main()
