import json
import unittest

from repo_ready.csv_profiler_d27n2_140 import COLUMN_TYPES, profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestColumnTypes(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,alpha\n2,2.5,false,2024-02-03,beta\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertTrue(set(c["type"] for c in report["columns"]) <= set(COLUMN_TYPES))

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("x\n1\n2.5\n3\n")
        col = _col(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["findings"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_most_common_type_decides_and_others_drift(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["findings"]["type_drift"],
            [{"line": 4, "column": 0, "name": "n", "value": "x",
              "type": "string", "expected_type": "int"}],
        )

    def test_drift_reported_in_short_column(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [4])

    def test_tie_prefers_more_general_type(self):
        report = profile_csv("v\n1\nabc\n")
        self.assertEqual(_col(report, "v")["type"], "string")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [2])

    def test_nan_and_inf_are_strings(self):
        report = profile_csv("v\nnan\ninf\n")
        self.assertEqual(_col(report, "v")["type"], "string")

    def test_iso_date_validation_and_bounds(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-02-30\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-12-31")
        self.assertEqual(col["max"], "2024-03-01")
        self.assertEqual(
            [d["line"] for d in report["findings"]["type_drift"]], [4]
        )

    def test_null_rate_distinct_and_bounds(self):
        report = profile_csv("a,b\n1,x\n,x\n3,\n")
        a = _col(report, "a")
        self.assertEqual(a["non_null_count"], 2)
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], round(1 / 3, 6))
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual(b["null_count"], 1)

    def test_bool_column_has_no_bounds(self):
        col = _col(profile_csv("b\ntrue\nFALSE\n"), "b")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_exact_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["findings"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_short_row_missing_cells_count_as_nulls(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(
            report["findings"]["high_null_columns"][0]["empty_lines"], [3]
        )

    def test_extra_cells_do_not_affect_columns(self):
        report = profile_csv("a\n1\n2,99\n")
        self.assertEqual(_col(report, "a")["distinct_count"], 2)
        self.assertEqual(report["columns"][0]["type"], "int")


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["findings"]["duplicate_headers"],
            [{"name": "id", "columns": [0, 2], "line": 1}],
        )
        self.assertEqual(report["column_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_no_duplicates_no_findings(self):
        self.assertEqual(
            profile_csv("a,b\n1,2\n")["findings"]["duplicate_headers"], []
        )


class TestHighNullAndEmptyCells(unittest.TestCase):
    def test_header_line_and_all_empty_cell_lines_reported(self):
        # Line 1 header, data lines 2..6; column a is empty on lines 2, 4 and 6.
        text = "a,b\n,1\n2,1\n,1\n3,1\n,\n"
        report = profile_csv(text)
        high = report["findings"]["high_null_columns"]
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["name"], "a")
        self.assertEqual(high[0]["header_line"], 1)
        self.assertEqual(high[0]["empty_lines"], [2, 4, 6])
        self.assertEqual(high[0]["row_count"], 5)

    def test_short_row_padding_is_listed_as_empty_line(self):
        text = "a,b\n1,2\n3\n"
        report = profile_csv(text)
        high = report["findings"]["high_null_columns"]
        self.assertEqual(high[0]["name"], "b")
        self.assertEqual(high[0]["header_line"], 1)
        self.assertEqual(high[0]["empty_lines"], [3])

    def test_threshold_controls_high_null(self):
        text = "a\n,\n,\n1\n"  # null rate 2/3
        self.assertEqual(len(profile_csv(text)["findings"]["high_null_columns"]), 1)
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.7)["findings"]["high_null_columns"], []
        )

    def test_threshold_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestLineNumbers(unittest.TestCase):
    def test_blank_lines_are_counted_but_skipped(self):
        report = profile_csv("\na,b\n\n1,2\n3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["findings"]["ragged_rows"][0]["line"], 5)

    def test_quoted_multiline_record_reported_at_start_line(self):
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(report["findings"]["ragged_rows"][0]["line"], 4)

    def test_drift_lines_sorted(self):
        report = profile_csv("n\n1\nx\n2\ny\n3\n")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["findings"]["type_drift"]],
            [(3, "x"), (5, "y")],
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["findings"]["ragged_rows"], [])

    def test_only_blank_lines(self):
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only_has_no_nulls_or_drift(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(report["findings"]["high_null_columns"], [])

    def test_all_null_column_is_high_null(self):
        report = profile_csv("a,b\n,1\n,2\n")
        self.assertEqual(_col(report, "a")["null_rate"], 1.0)
        self.assertEqual(report["findings"]["high_null_columns"][0]["empty_lines"], [2, 3])

    def test_non_string_input_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")


class TestDeterminismAndSerialisation(unittest.TestCase):
    TEXT = "id;name;when\n1;a;2024-01-01\n2;;2024-01-02\n2;b\n"

    def test_json_serialisable_and_stable(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)

    def test_columns_follow_header_order(self):
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "when"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_delimiter_sniffed(self):
        self.assertEqual(profile_csv(self.TEXT)["delimiter"], ";")
        self.assertEqual(profile_csv("a,b\n1,2\n")["delimiter"], ",")

    def test_explicit_delimiter_used(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["column_count"], 2)


if __name__ == "__main__":
    unittest.main()
