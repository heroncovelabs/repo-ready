import json
import unittest

from repo_ready.csv_profiler_d26o7b_015 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


def _findings(report, rule):
    return [f for f in report["findings"] if f["rule"] == rule]


class MixedTypeTests(unittest.TestCase):
    def test_infers_each_type(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,hello\n-2,2e3,FALSE,2023-12-31,world\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2\n2.5\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(_findings(report, "type_drift"), [])

    def test_most_common_type_decides_and_minority_is_drift(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        drift = _findings(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected"], "int")
        self.assertEqual(drift[0]["actual"], "string")

    def test_drift_reported_on_short_column_without_minimum_share(self):
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual([f["line"] for f in _findings(report, "type_drift")], [3])

    def test_tie_breaks_toward_earlier_type(self):
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(_col(report, "v")["type"], "int")

    def test_nulls_distinct_and_bounds(self):
        report = profile_csv("n,s\n3,b\n,a\n1,b\n")
        n = _col(report, "n")
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], round(1 / 3, 6))
        self.assertEqual((n["min"], n["max"]), (1, 3))
        s = _col(report, "s")
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_bool_column_has_no_bounds(self):
        col = _col(profile_csv("b\ntrue\nfalse\n"), "b")
        self.assertEqual((col["min"], col["max"]), (None, None))


class RaggedRowTests(unittest.TestCase):
    def test_short_row_reported_with_line(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n")
        ragged = _findings(report, "ragged_row")
        self.assertEqual(len(ragged), 1)
        self.assertEqual(ragged[0]["line"], 3)
        self.assertEqual((ragged[0]["expected"], ragged[0]["actual"]), (3, 2))

    def test_long_row_reported_and_extra_cell_ignored(self):
        report = profile_csv("a,b\n1,2\n3,4,5\n")
        self.assertEqual([f["line"] for f in _findings(report, "ragged_row")], [3])
        self.assertEqual(_col(report, "a")["non_null_count"], 2)

    def test_missing_cells_count_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)

    def test_line_number_is_record_start_across_quoted_newline(self):
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual([f["line"] for f in _findings(report, "ragged_row")], [4])

    def test_blank_lines_count_toward_line_numbers_but_not_rows(self):
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([f["line"] for f in _findings(report, "ragged_row")], [4])


class DuplicateHeaderTests(unittest.TestCase):
    def test_duplicate_header_reported_on_line_one(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        dup = _findings(report, "duplicate_header")
        self.assertEqual(len(dup), 1)
        self.assertEqual(dup[0]["line"], 1)
        self.assertEqual(dup[0]["name"], "id")
        self.assertEqual(dup[0]["indices"], [0, 2])

    def test_duplicate_columns_still_profiled_by_index(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])
        self.assertEqual(report["column_count"], 3)

    def test_unique_header_has_no_duplicate_finding(self):
        self.assertEqual(_findings(profile_csv("a,b\n1,2\n"), "duplicate_header"), [])


class HighNullTests(unittest.TestCase):
    def test_high_null_column_flagged_at_threshold(self):
        report = profile_csv("a,b\n1,\n2,\n", high_null_threshold=0.5)
        flagged = _findings(report, "high_null_column")
        self.assertEqual([f["column"] for f in flagged], ["b"])
        self.assertIsNone(flagged[0]["line"])

    def test_low_null_column_not_flagged(self):
        report = profile_csv("a,b\n1,\n2,x\n3,y\n", high_null_threshold=0.5)
        self.assertEqual(_findings(report, "high_null_column"), [])


class EmptyInputTests(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["findings"], [])

    def test_only_blank_lines(self):
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])

    def test_header_only_has_zero_rates_and_no_bounds(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual((col["min"], col["max"]), (None, None))
        self.assertEqual(report["findings"], [])

    def test_all_null_column_is_string_without_drift(self):
        report = profile_csv("a,b\n,1\n,2\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(_findings(report, "type_drift"), [])


class IsoDateTests(unittest.TestCase):
    def test_iso_dates_typed_and_bounded_chronologically(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-01"))

    def test_impossible_date_is_string(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = _findings(report, "type_drift")
        self.assertEqual([(f["line"], f["actual"]) for f in drift], [(3, "string")])

    def test_non_iso_date_is_string(self):
        report = profile_csv("d\n01/02/2024\n03/04/2024\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class ReportShapeTests(unittest.TestCase):
    def test_columns_in_header_order(self):
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_report_is_json_serialisable_and_deterministic(self):
        text = "d,v,x\n2024-01-01,1.5,a\n,2,\n2024-02-30,y,b\n1\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        json.dumps(first)

    def test_findings_sorted_by_line(self):
        report = profile_csv("a,b\n1,2\n3\nx,4\n")
        lines = [f["line"] for f in report["findings"] if f["line"] is not None]
        self.assertEqual(lines, sorted(lines))

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=2)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="")


if __name__ == "__main__":
    unittest.main()
