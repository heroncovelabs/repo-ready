import json
import unittest

from repo_ready.csv_profiler_d25o6b_103 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


def _anomalies(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.5,False,2024-01-03,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("x\n1\n2.5\n3\n")
        column = _col(report, "x")
        self.assertEqual(column["type"], "float")
        self.assertEqual(column["drift_count"], 0)
        self.assertEqual(_anomalies(report, "type_drift"), [])
        self.assertEqual(column["min"], 1.0)
        self.assertEqual(column["max"], 3.0)

    def test_most_common_type_decides_and_other_cells_are_drift(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        column = _col(report, "n")
        self.assertEqual(column["type"], "int")
        self.assertEqual(column["drift_count"], 1)
        drift = _anomalies(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["observed_type"], "string")

    def test_drift_is_reported_even_for_short_columns(self):
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        drift = _anomalies(report, "type_drift")
        self.assertEqual([a["line"] for a in drift], [3])

    def test_tie_between_types_goes_to_earlier_type_in_order(self):
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(len(_anomalies(report, "type_drift")), 1)

    def test_drift_line_numbers_count_header_as_line_one(self):
        report = profile_csv("a,b\n1,true\n2,false\n3,maybe\n4,true\n")
        drift = _anomalies(report, "type_drift")
        self.assertEqual([(a["column"], a["line"]) for a in drift], [("b", 4)])

    def test_null_rate_and_distinct_counts(self):
        report = profile_csv("a,b\n1,x\n,x\n2,\n,\n")
        a = _col(report, "a")
        b = _col(report, "b")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["distinct_count"], 1)

    def test_min_and_max_bounds(self):
        report = profile_csv("i,s\n10,pear\n-3,apple\n7,\n")
        self.assertEqual(_col(report, "i")["min"], -3)
        self.assertEqual(_col(report, "i")["max"], 10)
        self.assertEqual(_col(report, "s")["min"], "apple")
        self.assertEqual(_col(report, "s")["max"], "pear")

    def test_non_finite_float_text_is_string(self):
        report = profile_csv("v\n1e999\nabc\n")
        self.assertEqual(_col(report, "v")["type"], "string")


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_typed_iso_date_with_chronological_bounds(self):
        report = profile_csv("d\n2024-03-01\n1999-12-31\n2024-02-29\n")
        column = _col(report, "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "1999-12-31")
        self.assertEqual(column["max"], "2024-03-01")
        self.assertEqual(column["drift_count"], 0)

    def test_impossible_calendar_date_is_not_iso_date(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = _anomalies(report, "type_drift")
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(3, "2024-02-30")])

    def test_slash_dates_are_strings(self):
        report = profile_csv("d\n2024/01/01\n2024/01/02\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_exact_line_numbers(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual(
            [(r["line"], r["expected_fields"], r["actual_fields"]) for r in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(report["ragged_row_count"], 2)

    def test_ragged_rows_are_excluded_from_column_statistics(self):
        report = profile_csv("a,b\n1,x\n2\n3,y\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_col(report, "a")["distinct_count"], 2)
        self.assertEqual(_col(report, "b")["null_count"], 0)

    def test_quoted_multiline_record_reports_its_start_line(self):
        report = profile_csv('a,b\n1,"two\nlines"\n3\n')
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual([r["line"] for r in ragged], [4])

    def test_blank_lines_are_skipped_but_counted(self):
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual([r["line"] for r in _anomalies(report, "ragged_row")], [5])
        self.assertEqual(report["row_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported_with_all_positions(self):
        report = profile_csv("a,b,a\n1,2,3\n")
        dupes = _anomalies(report, "duplicate_header")
        self.assertEqual(len(dupes), 1)
        self.assertEqual(dupes[0]["name"], "a")
        self.assertEqual(dupes[0]["columns"], [1, 3])
        self.assertEqual(dupes[0]["line"], 1)

    def test_duplicate_columns_are_still_profiled_by_position(self):
        report = profile_csv("a,b,a\n1,x,2\n3,y,4\n")
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "a"])

    def test_unique_headers_report_no_duplicates(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(_anomalies(report, "duplicate_header"), [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_is_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        flagged = _anomalies(report, "high_null")
        self.assertEqual([(f["column"], f["null_rate"]) for f in flagged], [("b", round(2 / 3, 6))])

    def test_threshold_is_configurable(self):
        text = "a,b\n1,\n2,\n3,x\n"
        self.assertEqual(_anomalies(profile_csv(text, high_null_threshold=0.9), "high_null"), [])
        self.assertEqual(len(_anomalies(profile_csv(text, high_null_threshold=0.5), "high_null")), 1)

    def test_fully_populated_columns_are_not_flagged(self):
        report = profile_csv("a,b\n1,x\n2,y\n")
        self.assertEqual(_anomalies(report, "high_null"), [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text_gives_empty_report(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertIsNone(report["header_line"])

    def test_only_blank_lines_gives_empty_report(self):
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_gives_string_columns_without_rows(self):
        report = profile_csv("a,b\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_anomalies(report, "high_null"), [])

    def test_all_null_column_is_typed_string_and_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n")
        column = _col(report, "b")
        self.assertEqual(column["type"], "string")
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])
        self.assertEqual(len(_anomalies(report, "high_null")), 1)


class TestReportShape(unittest.TestCase):
    def test_columns_follow_header_order(self):
        report = profile_csv("z,m,a\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "m", "a"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_deterministic(self):
        text = "id;price;when\n1;2.5;2024-01-01\n2;x;bad\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)

    def test_anomalies_are_sorted_by_line(self):
        report = profile_csv("a,b\n1,x\n2\n3,4\n")
        lines = [a.get("line") or 0 for a in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))

    def test_semicolon_dialect_is_sniffed(self):
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_explicit_delimiter_overrides_sniffing(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(len(report["columns"]), 2)

    def test_invalid_arguments_are_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")


if __name__ == "__main__":
    unittest.main()
