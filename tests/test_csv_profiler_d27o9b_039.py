import json
import unittest

from repo_ready.csv_profiler_d27o9b_039 import profile_csv, to_json


def _col(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_infers_each_type(self) -> None:
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.0,False,2024-01-03,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        report = profile_csv("n\n1\n2\n3.5\n")
        column = _col(report, "n")
        self.assertEqual(column["type"], "float")
        self.assertEqual(column["drift_count"], 0)
        self.assertEqual(report["type_drift"], [])

    def test_most_common_type_decides_and_others_are_drift(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "index": 1,
                    "value": "x",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_short_column_drift_is_reported(self) -> None:
        report = profile_csv("n\n1\nx\n")
        # Tie between int and string resolves to the type seen first.
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual([d["line"] for d in report["type_drift"]], [3])

    def test_null_rate_distinct_and_bounds(self) -> None:
        text = "a,b\n3,\n1,x\n,x\n2,\n"
        report = profile_csv(text)
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 3)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 2)
        self.assertEqual(b["null_rate"], 0.5)
        self.assertEqual(b["distinct_count"], 1)
        self.assertEqual((b["min"], b["max"]), ("x", "x"))

    def test_float_bounds_are_floats(self) -> None:
        report = profile_csv("v\n1\n-2.5\n4\n")
        self.assertEqual((_col(report, "v")["min"], _col(report, "v")["max"]), (-2.5, 4.0))

    def test_bool_column_has_no_bounds(self) -> None:
        bool_col = _col(profile_csv("f\ntrue\nFALSE\n"), "f")
        self.assertEqual((bool_col["min"], bool_col["max"]), (None, None))


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_report_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cells_in_short_row_count_as_null(self) -> None:
        report = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(_col(report, "b")["null_rate"], 0.5)

    def test_line_numbers_account_for_multiline_quoted_fields(self) -> None:
        text = 'a,b\n"multi\nline",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        text = "a,b\n\n1,2\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_reports_duplicate_names_with_indices(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "indices": [1, 3], "line": 1}],
        )

    def test_duplicate_columns_stay_separate_in_order(self) -> None:
        report = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_unique_headers_report_nothing(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["ragged_rows"], [])

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n  \n")
        self.assertEqual(report["columns"], [])

    def test_header_only_gives_zero_rates(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        for column in report["columns"]:
            self.assertEqual(column["null_rate"], 0.0)
            self.assertEqual(column["null_count"], 0)
            self.assertEqual(column["type"], "string")

    def test_all_null_column(self) -> None:
        column = _col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(column["null_rate"], 1.0)
        self.assertEqual(column["distinct_count"], 0)
        self.assertEqual((column["min"], column["max"]), (None, None))


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_typed_and_bounded(self) -> None:
        column = _col(profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n"), "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["drift_count"], 0)
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))

    def test_impossible_date_is_string_not_iso_date(self) -> None:
        report = profile_csv("d\n2024-01-02\n2024-02-30\n2024-01-03\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            [(d["line"], d["actual_type"]) for d in report["type_drift"]],
            [(3, "string")],
        )

    def test_non_iso_date_formats_are_strings(self) -> None:
        report = profile_csv("d\n01/02/2024\n01/03/2024\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class TestHighNull(unittest.TestCase):
    def test_default_threshold_flags_columns_above_half(self) -> None:
        report = profile_csv("a,b,c\n1,,x\n2,,\n3,,\n4,5,\n")
        self.assertEqual(report["high_null_columns"], ["b", "c"])
        self.assertTrue(_col(report, "b")["high_null"])
        self.assertFalse(_col(report, "a")["high_null"])

    def test_threshold_is_strict(self) -> None:
        report = profile_csv("a\n1\n\n", high_null_threshold=0.5)
        self.assertEqual(report["high_null_columns"], [])

    def test_custom_threshold(self) -> None:
        report = profile_csv("a,b\n1,\n2,3\n", high_null_threshold=0.25)
        self.assertEqual(report["high_null_columns"], ["b"])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_semicolon_and_tab(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_explicit_delimiter_overrides_sniffing(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(report["column_count"], 2)

    def test_columns_sorted_by_position(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "a,b,c\n1,2025-01-01,x\n2,,y\n3\n1,2,3,4\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(to_json(first), to_json(second))
        self.assertEqual(json.loads(to_json(first)), json.loads(json.dumps(first)))


if __name__ == "__main__":
    unittest.main()
