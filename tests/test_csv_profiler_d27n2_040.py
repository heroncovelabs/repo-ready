import json
import unittest

from repo_ready.csv_profiler_d27n2_040 import (
    COLUMN_TYPES,
    CsvProfileError,
    profile_csv,
)


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report):
    return [f["kind"] for f in report["findings"]]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self) -> None:
        text = (
            "id,price,active,signed,when,label\n"
            "1,1.5,true,-3,2024-01-02,alpha\n"
            "2,2.25,no,4,2023-12-31,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "signed")["type"], "int")
        self.assertEqual(column(report, "when")["type"], "iso_date")
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual(report["findings"], [])
        self.assertTrue(report["clean"])
        self.assertEqual(report["rows"], 2)

    def test_column_order_follows_header(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_type_names_are_known(self) -> None:
        report = profile_csv("a,b\n1,x\n")
        for col in report["columns"]:
            self.assertIn(col["type"], COLUMN_TYPES)

    def test_int_column_bounds_and_distinct(self) -> None:
        report = profile_csv("n\n3\n-1\n3\n10\n")
        col = column(report, "n")
        self.assertEqual(col["min"], -1)
        self.assertEqual(col["max"], 10)
        self.assertEqual(col["distinct_count"], 3)

    def test_float_column_bounds(self) -> None:
        report = profile_csv("x\n0.5\n-2.25\n1e1\n")
        col = column(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], -2.25)
        self.assertEqual(col["max"], 10.0)

    def test_iso_date_bounds_are_iso_strings(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-01-01\n2024-01-15\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-01-01")
        self.assertEqual(col["max"], "2024-02-29")

    def test_invalid_iso_dates_make_string_column(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_bool_column_has_no_bounds(self) -> None:
        col = column(profile_csv("b\ntrue\nFALSE\n"), "b")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_string_column_has_no_bounds(self) -> None:
        col = column(profile_csv("s\nbanana\napple\n"), "s")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["min"], "apple")
        self.assertEqual(col["max"], "banana")

    def test_numbers_with_surrounding_spaces_are_trimmed(self) -> None:
        report = profile_csv("n, m\n 4 , 1.0 \n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "m")["type"], "float")


class TestNullsAndDistinct(unittest.TestCase):
    def test_null_rate_and_counts(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n,x\n4,\n")
        a = column(report, "a")
        b = column(report, "b")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 0.5)
        self.assertEqual(b["distinct_count"], 1)

    def test_empty_column_is_string_with_no_bounds(self) -> None:
        col = column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_high_null_column_reported_on_header_line(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.5)
        findings = [f for f in report["findings"] if f["kind"] == "high_null_column"]
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["line"], 1)
        self.assertEqual(findings[0]["column"], "b")

    def test_high_null_threshold_boundary_is_inclusive(self) -> None:
        text = "a,b\n,1\nx,2\n"
        self.assertIn("high_null_column", kinds(profile_csv(text, high_null_threshold=0.5)))
        self.assertNotIn("high_null_column", kinds(profile_csv(text, high_null_threshold=0.51)))

    def test_no_high_null_finding_without_nulls(self) -> None:
        self.assertNotIn(
            "high_null_column",
            kinds(profile_csv("a\nx\ny\n", high_null_threshold=0.0)),
        )

    def test_every_finding_has_a_line(self) -> None:
        text = "a,a,b\n1,2\n,,\n1,x,3\n"
        report = profile_csv(text, high_null_threshold=0.3)
        self.assertTrue(report["findings"])
        for finding in report["findings"]:
            self.assertIsNotNone(finding["line"])
            self.assertIsInstance(finding["line"], int)
            self.assertGreaterEqual(finding["line"], 1)


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [f for f in report["findings"] if f["kind"] == "ragged_row"]
        self.assertEqual([f["line"] for f in ragged], [3, 4])
        self.assertEqual(report["rows"], 1)

    def test_ragged_rows_do_not_count_toward_columns(self) -> None:
        col = column(profile_csv("a,b\n1,2\n9\n3,4\n"), "a")
        self.assertEqual(col["null_count"], 0)
        self.assertEqual(col["max"], 3)

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        text = "a,b\n1,2\n\n3\n"
        report = profile_csv(text)
        ragged = [f for f in report["findings"] if f["kind"] == "ragged_row"]
        self.assertEqual([f["line"] for f in ragged], [4])

    def test_quoted_multiline_record_line_number(self) -> None:
        text = 'a,b\n"x\ny",2\n3\n'
        report = profile_csv(text)
        ragged = [f for f in report["findings"] if f["kind"] == "ragged_row"]
        self.assertEqual(len(ragged), 1)
        self.assertEqual(ragged[0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_header_line(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        dup = [f for f in report["findings"] if f["kind"] == "duplicate_header"]
        self.assertEqual(len(dup), 1)
        self.assertEqual(dup[0]["line"], 1)
        self.assertEqual(dup[0]["column"], "id")

    def test_all_columns_still_profiled_with_duplicates(self) -> None:
        report = profile_csv("x,x\n1,a\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "x"])


class TestTypeDrift(unittest.TestCase):
    def test_int_column_with_one_word_keeps_int_bounds(self) -> None:
        report = profile_csv("n\n1\n2\nabc\n5\n")
        col = column(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["min"], 1)
        self.assertEqual(col["max"], 5)
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["column"], "n")

    def test_float_column_with_one_word_keeps_float_bounds(self) -> None:
        report = profile_csv("x\n1.5\n2.5\nNaNish\n0.25\n")
        col = column(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], 0.25)
        self.assertEqual(col["max"], 2.5)
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual([f["line"] for f in drift], [4])

    def test_drift_in_date_column_flagged_at_exact_line(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\n3,2024-13-03\n4,2024-01-04\n"
        report = profile_csv(text)
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2024-01-01")
        self.assertEqual(col["max"], "2024-01-04")
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual([f["line"] for f in drift], [4])

    def test_bool_drift_flagged(self) -> None:
        report = profile_csv("b\ntrue\nfalse\nmaybe\ntrue\n")
        self.assertEqual(column(report, "b")["type"], "bool")
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual([f["line"] for f in drift], [4])

    def test_column_with_no_dominant_type_is_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nx\ny\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(kinds(report), [])


class TestAwkwardInputs(unittest.TestCase):
    def test_every_finding_kind_carries_a_line(self) -> None:
        text = "a,a,b\n1,2\n,,\n1,x,3\n4,5,6\n7,8,9\n"
        report = profile_csv(text, high_null_threshold=0.15)
        self.assertEqual(
            set(kinds(report)),
            {"ragged_row", "duplicate_header", "high_null_column", "type_drift"},
        )
        for finding in report["findings"]:
            self.assertIsInstance(finding["line"], int)
            self.assertGreaterEqual(finding["line"], 1)
        drift_text = "n\n1\n2\n3\nabc\n"
        drift = profile_csv(drift_text)["findings"]
        self.assertEqual([(f["kind"], f["line"]) for f in drift], [("type_drift", 5)])
        for finding in report["findings"]:
            self.assertIn("line", finding)
            self.assertIsInstance(finding["line"], int)

    def test_word_in_iso_date_column_is_drift_at_its_line(self) -> None:
        report = profile_csv("d\n2024-01-01\nnot-a-date\n2024-01-03\n2024-01-04\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(column(report, "d")["max"], "2024-01-04")
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual([f["line"] for f in drift], [3])

    def test_bool_word_in_int_column_is_drift_not_int(self) -> None:
        report = profile_csv("n\n1\n2\n3\ntrue\n")
        self.assertEqual(column(report, "n")["type"], "int")
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual([f["line"] for f in drift], [5])

    def test_first_and_last_rows_drift_lines(self) -> None:
        report = profile_csv("n\nabc\n1\n2\n3\n4\nzzz\n")
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual([f["line"] for f in drift], [2, 7])
        self.assertEqual(column(report, "n")["min"], 1)
        self.assertEqual(column(report, "n")["max"], 4)

    def test_empty_header_name_is_kept_as_empty_string(self) -> None:
        report = profile_csv(",b\n1,2\n")
        self.assertEqual(column(report, "")["type"], "int")

    def test_float_with_one_word_reports_drift_at_exact_line(self) -> None:
        report = profile_csv("x\n1.0\n2.0\nbad\n3.0\n")
        drift = [f for f in report["findings"] if f["kind"] == "type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["column"], "x")
        self.assertEqual(column(report, "x")["max"], 3.0)

    def test_report_survives_json_round_trip_with_bool_and_int(self) -> None:
        report = profile_csv("b,n\ntrue,1\nfalse,0\n")
        decoded = json.loads(json.dumps(report))
        self.assertIs(decoded["columns"][0]["min"], None)
        self.assertEqual(decoded["columns"][1]["max"], 1)
        self.assertEqual(column(decoded, "b")["type"], "bool")


class TestEmptyAndMalformed(unittest.TestCase):
    def test_header_only_input(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["rows"], 0)
        self.assertEqual(report["findings"], [])
        self.assertTrue(report["clean"])
        for col in report["columns"]:
            self.assertEqual(col["null_rate"], 0.0)
            self.assertIsNone(col["min"])

    def test_empty_text_raises(self) -> None:
        for bad in ("", "   \n\t\n"):
            with self.subTest(bad=bad), self.assertRaises(CsvProfileError):
                profile_csv(bad)

    def test_non_string_text_raises(self) -> None:
        for bad in (None, 5, b"a,b\n"):
            with self.subTest(bad=bad), self.assertRaises(CsvProfileError):
                profile_csv(bad)  # type: ignore[arg-type]

    def test_bad_delimiter_raises(self) -> None:
        for bad in ("", ",,", None):
            with self.subTest(bad=bad), self.assertRaises(CsvProfileError):
                profile_csv("a,b\n1,2\n", delimiter=bad)  # type: ignore[arg-type]

    def test_bad_threshold_raises(self) -> None:
        for bad in (-0.1, 1.5, "0.5", True, None):
            with self.subTest(bad=bad), self.assertRaises(CsvProfileError):
                profile_csv("a\n1\n", high_null_threshold=bad)  # type: ignore[arg-type]

    def test_error_type_is_value_error(self) -> None:
        self.assertTrue(issubclass(CsvProfileError, ValueError))

    def test_custom_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n", delimiter=";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["type"], "int")


class TestDeterminismAndSerialization(unittest.TestCase):
    def test_report_is_json_serializable_and_repeatable(self) -> None:
        text = "id,d,v\n1,2024-01-01,1.5\n,2024-01-02,x\n1,bad,2\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        encoded = json.dumps(first, sort_keys=True)
        self.assertEqual(json.loads(encoded), first)

    def test_findings_sorted_by_line(self) -> None:
        text = "a,a\n1\n2,3,4\n"
        report = profile_csv(text)
        lines = [f["line"] for f in report["findings"]]
        self.assertEqual(lines, sorted(lines))

    def test_clean_flag_matches_findings(self) -> None:
        self.assertFalse(profile_csv("a\n1\n2\nx\n")["clean"])
        self.assertTrue(profile_csv("a\n1\n2\n")["clean"])


if __name__ == "__main__":
    unittest.main()
