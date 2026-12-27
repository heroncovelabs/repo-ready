import json
import unittest

from repo_ready.csv_profiler_d27o9a_103 import profile_csv_text


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_int_column_type_and_bounds(self):
        r = profile_csv_text("a\n1\n2\n3\n")
        c = _col(r, "a")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (1, 3))
        self.assertEqual(c["distinct"], 3)
        self.assertEqual(c["drift_count"], 0)

    def test_int_counts_as_float_once_column_holds_float(self):
        r = profile_csv_text("a\n1\n2.5\n3\n")
        c = _col(r, "a")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.0, 3.0))
        self.assertEqual(r["type_drift"], [])

    def test_bool_column(self):
        r = profile_csv_text("flag\nTrue\nfalse\nTRUE\n")
        c = _col(r, "flag")
        self.assertEqual(c["type"], "bool")
        self.assertEqual(c["distinct"], 3)  # distinct counts raw stripped strings

    def test_string_column_and_null_rate(self):
        r = profile_csv_text("name\nann\n  \nbob\n")
        c = _col(r, "name")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["rows"], 3)
        self.assertEqual(c["nulls"], 1)
        self.assertEqual(c["null_rate"], 1 / 3)
        self.assertEqual(c["non_null"], 2)

    def test_drift_in_short_column_reports_exact_line(self):
        # header line 1; values on lines 2-5; the "x" is on line 4.
        r = profile_csv_text("a\n1\n2\nx\n3\n")
        c = _col(r, "a")
        self.assertEqual(c["type"], "int")
        self.assertEqual(r["type_drift"], [{
            "line": 4,
            "column": "a",
            "column_index": 1,
            "expected_type": "int",
            "observed_type": "string",
        }])
        self.assertEqual(c["drift_count"], 1)

    def test_drift_cell_is_not_counted_as_matching_bound(self):
        r = profile_csv_text("a\n1\nx\n3\n")
        c = _col(r, "a")
        self.assertEqual((c["min"], c["max"]), (1, 3))

    def test_tie_goes_to_string_and_other_cells_drift(self):
        r = profile_csv_text("a\n1\nx\n")
        self.assertEqual(_col(r, "a")["type"], "string")
        self.assertEqual([d["line"] for d in r["type_drift"]], [2])

    def test_multiple_drift_types_in_one_column(self):
        r = profile_csv_text("a\n1\n2\n3\n2024-01-02\ntrue\n")
        self.assertEqual(_col(r, "a")["type"], "int")
        drift = [(d["line"], d["observed_type"]) for d in r["type_drift"]]
        self.assertEqual(drift, [(5, "iso_date"), (6, "bool")])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self):
        r = profile_csv_text("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(r["ragged_rows"], [
            {"line": 3, "expected": 2, "actual": 1},
            {"line": 4, "expected": 2, "actual": 3},
        ])
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(_col(r, "a")["rows"], 2)

    def test_quoted_multiline_field_shifts_line_numbers(self):
        r = profile_csv_text('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_truly_empty_lines_are_skipped_not_nulls(self):
        r = profile_csv_text("a\n1\n\n2\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        r = profile_csv_text("id,name,id\n1,a,2\n")
        self.assertEqual(r["duplicate_headers"], [{"line": 1, "name": "id", "columns": [1, 3]}])

    def test_duplicate_header_line_after_blank_leading_line(self):
        r = profile_csv_text('\n"id",id\n1,2\n')
        self.assertEqual(r["header_line"], 2)
        self.assertEqual(r["duplicate_headers"], [{"line": 2, "name": "id", "columns": [1, 2]}])

    def test_columns_kept_in_header_order_with_duplicates(self):
        r = profile_csv_text("id,name,id\n1,a,2\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])
        self.assertEqual([c["index"] for c in r["columns"]], [1, 2, 3])

    def test_no_duplicates_reports_empty_list(self):
        self.assertEqual(profile_csv_text("a,b\n1,2\n")["duplicate_headers"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_high_null_column_flagged(self):
        r = profile_csv_text("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(r["high_null_columns"], [
            {"name": "b", "index": 2, "null_rate": 2 / 3},
        ])

    def test_threshold_is_configurable(self):
        r = profile_csv_text("a,b\n1,\n2,x\n", high_null_threshold=0.6)
        self.assertEqual(r["high_null_columns"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv_text("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(r["ragged_rows"], [])

    def test_header_only(self):
        r = profile_csv_text("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        c = _col(r, "a")
        self.assertEqual(c["null_rate"], 0.0)
        self.assertEqual((c["min"], c["max"]), (None, None))
        self.assertEqual(r["high_null_columns"], [])

    def test_all_blank_values(self):
        r = profile_csv_text("a\n  \n\t\n")
        c = _col(r, "a")
        self.assertEqual(c["nulls"], 2)
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["distinct"], 0)

    def test_invalid_delimiter_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv_text("a\n1\n", delimiter="ab")


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self):
        r = profile_csv_text("d\n2024-01-02\n2023-12-31\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-01-02"))

    def test_invalid_calendar_date_is_string(self):
        r = profile_csv_text("d\n2024-02-30\n2024-01-02\n2024-01-03\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual([d["line"] for d in r["type_drift"]], [2])

    def test_non_iso_date_format_is_drift(self):
        r = profile_csv_text("d\n2024-01-02\n02/01/2024\n2024-01-03\n")
        self.assertEqual(r["type_drift"][0]["line"], 3)
        self.assertEqual(r["type_drift"][0]["observed_type"], "string")


class TestDeterministicReport(unittest.TestCase):
    TEXT = "id,name,score,when,ok\n1,ann,2.5,2024-01-01,true\n2,,3,2024-01-05,\n3,x\n"

    def test_json_serializable_and_stable(self):
        a = json.dumps(profile_csv_text(self.TEXT), sort_keys=True)
        b = json.dumps(profile_csv_text(self.TEXT), sort_keys=True)
        self.assertEqual(a, b)

    def test_columns_sorted_by_header_order(self):
        r = profile_csv_text(self.TEXT)
        self.assertEqual([c["name"] for c in r["columns"]],
                         ["id", "name", "score", "when", "ok"])


if __name__ == "__main__":
    unittest.main()
