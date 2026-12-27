import json
import unittest

from repo_ready.csv_profiler_d27o9b_078 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def _anoms(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestMixedTypes(unittest.TestCase):
    def test_int_column_and_bounds(self):
        report = profile_csv("a,b\n1,x\n2,y\n3,x\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))
        self.assertEqual(col["distinct_count"], 3)
        self.assertEqual(col["null_count"], 0)
        self.assertEqual(report["anomalies"], [])

    def test_int_promotes_to_float_when_float_present(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.0, 3.0))
        self.assertEqual(_anoms(report, "type_drift"), [])

    def test_bool_column(self):
        report = profile_csv("flag,n\nTrue,1\nfalse,2\n,3\nTRUE,4\n")
        col = _col(report, "flag")
        self.assertEqual(col["type"], "bool")
        self.assertEqual(col["null_count"], 1)
        self.assertAlmostEqual(col["null_rate"], 0.25)
        self.assertIsNone(col["min"])

    def test_string_column_bounds_are_lexicographic(self):
        report = profile_csv("s\nbanana\napple\ncherry\n")
        col = _col(report, "s")
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("apple", "cherry"))

    def test_majority_type_decides_and_minority_cells_are_drift_with_lines(self):
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        drift = _anoms(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["column"], "a")
        self.assertEqual(drift[0]["expected"], "int")
        self.assertEqual(drift[0]["observed"], "string")

    def test_short_column_drift_is_reported(self):
        report = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual([a["line"] for a in _anoms(report, "type_drift")], [4])
        report = profile_csv("a\n1\nx\n")
        self.assertEqual([a["line"] for a in _anoms(report, "type_drift")], [3])

    def test_tie_breaks_by_type_priority(self):
        report = profile_csv("a\n1\nx\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual([a["line"] for a in _anoms(report, "type_drift")], [3])

    def test_all_null_column_is_string_without_drift(self):
        report = profile_csv("a,b\n,1\n  ,2\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertIsNone(col["min"])
        self.assertEqual(_anoms(report, "type_drift"), [])

    def test_strings_that_look_numeric_but_are_not(self):
        report = profile_csv("a\n1_000\nnan\ninf\n1e\n")
        self.assertEqual(_col(report, "a")["type"], "string")

    def test_drift_line_numbers_count_physical_lines_for_quoted_newlines(self):
        report = profile_csv('a,b\n1,"multi\nline"\nx,2\n3,4\n')
        drift = _anoms(report, "type_drift")
        # Record "multi\nline" starts on line 2; record "x,2" is on physical line 4.
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(2, "b"), (4, "a")])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = _anoms(report, "ragged_row")
        self.assertEqual(
            [(r["line"], r["expected"], r["found"]) for r in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )

    def test_missing_cells_count_as_nulls(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(_col(report, "a")["null_count"], 0)

    def test_blank_lines_are_skipped_and_line_numbers_stay_physical(self):
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual([r["line"] for r in _anoms(report, "ragged_row")], [4])
        self.assertEqual(report["row_count"], 2)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_with_positions_and_line_one(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        dup = _anoms(report, "duplicate_header")
        self.assertEqual(len(dup), 1)
        self.assertEqual(dup[0]["column"], "id")
        self.assertEqual(dup[0]["positions"], [1, 3])
        self.assertEqual(dup[0]["line"], 1)

    def test_columns_keep_header_order_even_with_duplicates(self):
        report = profile_csv("x,x,y\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "x", "y"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)

    def test_whitespace_and_blank_lines_only(self):
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)

    def test_threshold_validated(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        report = profile_csv("d\n2024-01-05\n2023-12-31\n2024-02-29\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(report["anomalies"], [])

    def test_invalid_calendar_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual([a["line"] for a in _anoms(report, "type_drift")], [2])

    def test_non_iso_date_format_is_drift(self):
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        drift = _anoms(report, "type_drift")
        self.assertEqual([(a["line"], a["observed"]) for a in drift], [(3, "string")])


class TestQualityAndDeterminism(unittest.TestCase):
    def test_high_null_column_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n3,5\n")
        high = _anoms(report, "high_null")
        self.assertEqual([h["column"] for h in high], ["b"])
        self.assertEqual(high[0]["null_rate"], round(2 / 3, 6))

    def test_high_null_threshold_is_configurable(self):
        text = "a,b\n1,\n2,\n3,5\n"
        self.assertEqual(_anoms(profile_csv(text, high_null_threshold=0.9), "high_null"), [])

    def test_dialect_detection_semicolon(self):
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_json_serializable_and_deterministic(self):
        text = "a,b,a\n1,2.5,x\n2,,2024-01-01\n3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        kinds = [a["kind"] for a in first["anomalies"]]
        self.assertIn("duplicate_header", kinds)
        self.assertIn("ragged_row", kinds)


if __name__ == "__main__":
    unittest.main()
