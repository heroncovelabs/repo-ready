import json
import unittest

from repo_ready.csv_profiler_d24a6_145 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestColumnTypes(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n-2\n+3\n")
        c = _col(r, "n")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (-2, 3))

    def test_float_column_mixing_int_and_float(self):
        r = profile_csv("x\n1\n2.5\n-0.25\n")
        c = _col(r, "x")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (-0.25, 2.5))
        self.assertIsInstance(c["min"], float)

    def test_bool_column_is_case_insensitive_and_has_no_bounds(self):
        r = profile_csv("b\ntrue\nFALSE\nTrue\n")
        c = _col(r, "b")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])
        self.assertEqual(c["distinct_count"], 3)  # raw values are counted

    def test_numeric_text_of_0_and_1_is_int_not_bool(self):
        self.assertEqual(_col(profile_csv("v\n0\n1\n"), "v")["type"], "int")

    def test_mixed_types_resolve_to_string_with_lexicographic_bounds(self):
        r = profile_csv("m\n10\nabc\n")
        c = _col(r, "m")
        self.assertEqual(c["type"], "string")
        self.assertEqual((c["min"], c["max"]), ("10", "abc"))

    def test_nan_inf_and_overflow_are_strings_not_floats(self):
        r = profile_csv("f\nnan\ninf\n1e999\n")
        self.assertEqual(_col(r, "f")["type"], "string")

    def test_null_rate_distinct_count_and_nulls(self):
        r = profile_csv("a,b\n1,\n1,  \n2,x\n,x\n")
        a = _col(r, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 2)
        b = _col(r, "b")
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 0.5)
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(b["type"], "string")

    def test_all_null_column_is_string_with_no_bounds(self):
        r = profile_csv("z\n,\n,\n")
        c = _col(r, "z")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column_with_bounds(self):
        r = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-03-01"))

    def test_impossible_or_non_iso_dates_are_strings(self):
        for value in ("2024-02-30", "2024-1-5", "01/02/2024", "2024-01-02T10:00"):
            with self.subTest(value=value):
                r = profile_csv(f"d\n{value}\n")
                self.assertEqual(_col(r, "d")["type"], "string")

    def test_leap_day_is_valid_iso_date(self):
        self.assertEqual(_col(profile_csv("d\n2024-02-29\n"), "d")["type"], "iso_date")


class TestRaggedRows(unittest.TestCase):
    def test_short_row_reported_with_line_number(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 3, "actual": 2}],
        )

    def test_long_row_reported_and_extra_cells_ignored(self):
        r = profile_csv("a,b\n1,2,3\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [{"line": 2, "expected": 2, "actual": 3}],
        )
        self.assertEqual(r["row_count"], 1)

    def test_line_number_counts_blank_lines_and_multiline_quoted_fields(self):
        text = 'a,b\n\n"x\ny",2\n3\n'
        r = profile_csv(text)
        # Blank line 2 is skipped; the record starting on line 3 spans two
        # physical lines but is well-formed; the short row is on line 5.
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [{"line": 5, "expected": 2, "actual": 1}],
        )

    def test_no_ragged_rows_when_widths_match(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported_with_indices(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [0, 2], "line": 1}],
        )

    def test_duplicate_detection_ignores_surrounding_whitespace(self):
        r = profile_csv("id, id \n1,2\n")
        self.assertEqual(r["anomalies"]["duplicate_headers"][0]["name"], "id")

    def test_duplicate_columns_are_still_profiled_in_order(self):
        r = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["x", "x"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1])
        self.assertEqual(_col(r, "x"), r["columns"][0])  # first match


class TestHighNullColumns(unittest.TestCase):
    def test_columns_at_or_above_threshold_reported(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n4,\n", high_null_threshold=0.75)
        self.assertEqual(
            r["anomalies"]["high_null_columns"],
            [{"name": "b", "null_rate": 0.75, "threshold": 0.75}],
        )

    def test_default_threshold_is_half(self):
        r = profile_csv("a,b\n1,\n2,x\n")
        self.assertEqual([h["name"] for h in r["anomalies"]["high_null_columns"]], ["b"])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold="0.5")


class TestTypeDrift(unittest.TestCase):
    def test_drift_rows_reported_with_exact_line_numbers(self):
        text = "id,when\n1,2024-01-01\n2,2024-01-02\n3,soon\n4,2024-01-04\n"
        r = profile_csv(text)
        self.assertEqual(
            r["anomalies"]["type_drift_rows"],
            [
                {
                    "line": 4,
                    "column": "when",
                    "value": "soon",
                    "expected_type": "iso_date",
                    "actual_type": "string",
                }
            ],
        )

    def test_int_cells_do_not_drift_in_float_column(self):
        r = profile_csv("x\n1.5\n2\n3.5\n")
        self.assertEqual(r["anomalies"]["type_drift_rows"], [])

    def test_drift_rows_sorted_by_line_then_column(self):
        drift = profile_csv("a,b\n1,2\n3,4\nxx,yy\nzz,5\n")["anomalies"]["type_drift_rows"]
        self.assertEqual(
            [(d["line"], d["column"]) for d in drift],
            [(4, "a"), (4, "b"), (5, "a")],
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 0)
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["anomalies"]["ragged_rows"], [])

    def test_only_blank_lines(self):
        r = profile_csv("\n\n   \n")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)

    def test_header_only_has_no_rates(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 2)
        for c in r["columns"]:
            self.assertIsNone(c["null_rate"])
            self.assertEqual(c["null_count"], 0)
        self.assertEqual(r["anomalies"]["high_null_columns"], [])


class TestDialectAndReport(unittest.TestCase):
    def test_semicolon_delimiter_detected(self):
        r = profile_csv("a;b;c\n1;2;3\n4;5;6\n")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(r["column_count"], 3)

    def test_tab_delimiter_detected(self):
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_explicit_delimiter_overrides_detection(self):
        r = profile_csv("a|b;c\n1|2;3\n", delimiter="|")
        self.assertEqual(r["column_count"], 2)

    def test_delimiter_inside_quotes_is_not_split(self):
        r = profile_csv('a,b\n"x,y",2\n')
        self.assertEqual(_col(r, "a")["type"], "string")
        self.assertEqual(r["row_count"], 1)

    def test_columns_in_header_order(self):
        r = profile_csv("zeta,alpha,mid\n1,2,3\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["zeta", "alpha", "mid"])

    def test_report_is_deterministic_and_json_serializable(self):
        text = "id,when,score\n1,2024-01-01,1.5\n2,bad,\n3,2024-01-03,2\n4\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
