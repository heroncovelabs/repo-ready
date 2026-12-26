import json
import unittest

from repo_ready.csv_profiler_d25o6b_003 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n2\n-3\n")
        c = _col(r, "n")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (-3, 2))

    def test_float_column_absorbs_int_cells(self):
        r = profile_csv("x\n1\n2.5\n3\n")
        c = _col(r, "x")
        self.assertEqual(c["type"], "float")
        self.assertEqual(c["drift_count"], 0)
        self.assertEqual(r["type_drift"], [])
        self.assertEqual((c["min"], c["max"]), (1.0, 3.0))

    def test_bool_column(self):
        r = profile_csv("b\nTrue\nfalse\n")
        self.assertEqual(_col(r, "b")["type"], "bool")
        self.assertIsNone(_col(r, "b")["min"])

    def test_string_column(self):
        r = profile_csv("s\nalpha\nbeta\n")
        c = _col(r, "s")
        self.assertEqual(c["type"], "string")
        self.assertEqual((c["min"], c["max"]), ("alpha", "beta"))

    def test_non_finite_float_text_is_string(self):
        r = profile_csv("f\n1e400\n2e400\n")
        self.assertEqual(_col(r, "f")["type"], "string")

    def test_all_null_column_is_string(self):
        r = profile_csv("a,b\n1,\n2,\n")
        c = _col(r, "b")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertIsNone(c["min"])

    def test_null_rate_and_distinct_count(self):
        r = profile_csv("a,b\n1,x\n,x\n1,x\n2,x\n")
        c = _col(r, "a")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["null_rate"], 0.25)
        self.assertEqual(c["distinct_count"], 2)
        self.assertEqual(c["row_count"], 4)

    def test_mixed_types_most_common_decides(self):
        r = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "v")["type"], "int")

    def test_tie_uses_first_seen_type(self):
        r = profile_csv("v\nx\n1\n")
        self.assertEqual(_col(r, "v")["type"], "string")
        self.assertEqual(
            [d["line"] for d in r["type_drift"]], [3]
        )


class TestTypeDrift(unittest.TestCase):
    def test_short_column_drift_reported_with_line(self):
        r = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(len(r["type_drift"]), 1)
        d = r["type_drift"][0]
        self.assertEqual(d["line"], 4)
        self.assertEqual(d["value"], "x")
        self.assertEqual(d["column"], "v")
        self.assertEqual(d["expected_type"], "int")
        self.assertEqual(d["observed_type"], "string")

    def test_drift_line_accounts_for_blank_lines_and_quoted_newlines(self):
        r = profile_csv('a,b\n"x\ny",1\n\nz,oops\n')
        self.assertEqual(
            [(d["line"], d["column"]) for d in r["type_drift"]], [(5, "b")]
        )

    def test_iso_date_column_drift(self):
        r = profile_csv("d\n2024-01-01\n2024-02-01\nnot-a-date\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual(r["type_drift"][0]["line"], 4)

    def test_no_drift_in_clean_column(self):
        r = profile_csv("a\n1\n2\n")
        self.assertEqual(r["type_drift"], [])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_trailing_field_counts_as_null(self):
        r = profile_csv("a,b\n1,2\n3\n")
        c = _col(r, "b")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["row_count"], 2)

    def test_no_ragged_rows_when_widths_match(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_indices(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["duplicate_headers"], [{"name": "id", "indices": [0, 2]}]
        )

    def test_duplicate_columns_still_profiled_in_order(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])

    def test_unique_headers_not_flagged(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_column_at_threshold_is_high_null(self):
        r = profile_csv("a,b\n1,\n2,\n")
        self.assertTrue(_col(r, "b")["high_null"])
        self.assertFalse(_col(r, "a")["high_null"])
        self.assertEqual(r["high_null_columns"], ["b"])

    def test_custom_threshold(self):
        r = profile_csv("a,b\n1,\n2,2\n3,\n", high_null_threshold=0.9)
        self.assertEqual(r["high_null_columns"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertIsNone(r["header_line"])
        self.assertEqual(r["type_drift"], [])

    def test_blank_lines_only(self):
        r = profile_csv("\n\n")
        self.assertEqual(r["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        self.assertEqual(_col(r, "a")["null_rate"], 0.0)
        self.assertFalse(_col(r, "a")["high_null"])

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_typed_and_bounded(self):
        r = profile_csv("d\n2024-02-29\n2023-12-31\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-02-29"))

    def test_impossible_calendar_date_is_string(self):
        r = profile_csv("d\n2023-02-29\n2023-02-28\n")
        self.assertEqual(_col(r, "d")["type"], "string")

    def test_datetime_with_time_is_not_iso_date(self):
        r = profile_csv("d\n2024-01-01T10:00:00\n2024-01-02\n")
        self.assertEqual(_col(r, "d")["type"], "string")


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_dialect_detected(self):
        r = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])

    def test_bom_and_crlf_are_handled(self):
        r = profile_csv("\ufeffa,b\r\n1,2\r\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        self.assertEqual(r["header_line"], 1)

    def test_output_is_json_serializable_and_deterministic(self):
        text = "a,b,c\n1,2.5,2024-01-01\n,x,\n3,4\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)

    def test_columns_sorted_by_column_order(self):
        r = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in r["columns"]], [0, 1, 2])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
