import json
import unittest

from repo_ready.csv_profiler_d26o7a_103 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    TEXT = (
        "id,price,active,created,label\n"
        "1,1.5,true,2024-01-02,alpha\n"
        "2,2,false,2024-03-04,beta\n"
        "3,-4.25,TRUE,2023-12-31,gamma\n"
    )

    def setUp(self) -> None:
        self.report = profile_csv(self.TEXT)

    def test_int_column_type_and_bounds(self) -> None:
        col = column(self.report, "id")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))

    def test_float_column_absorbs_ints(self) -> None:
        col = column(self.report, "price")
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (-4.25, 2.0))
        self.assertEqual(col["drift_lines"], [])

    def test_bool_column_type_without_bounds(self) -> None:
        col = column(self.report, "active")
        self.assertEqual(col["type"], "bool")
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_iso_date_column_type(self) -> None:
        col = column(self.report, "created")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-03-04"))

    def test_string_column_type_and_distinct_count(self) -> None:
        col = column(self.report, "label")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["distinct_count"], 3)
        self.assertEqual((col["min"], col["max"]), ("alpha", "gamma"))

    def test_null_rate_and_distinct_count_numeric(self) -> None:
        col = column(self.report, "id")
        self.assertEqual(col["null_count"], 0)
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(col["distinct_count"], 3)

    def test_row_and_column_counts(self) -> None:
        self.assertEqual(self.report["row_count"], 3)
        self.assertEqual(self.report["column_count"], 5)
        self.assertEqual([c["name"] for c in self.report["columns"]],
                         ["id", "price", "active", "created", "label"])
        self.assertEqual([c["index"] for c in self.report["columns"]], [0, 1, 2, 3, 4])

    def test_nulls_counted_per_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,  \n3,x\n4,y\n")
        col = column(report, "b")
        self.assertEqual(col["null_count"], 2)
        self.assertEqual(col["null_rate"], 0.5)
        self.assertTrue(col["high_null"])
        self.assertEqual(col["distinct_count"], 2)

    def test_dominant_type_wins_and_others_are_drift(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        col = column(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["drift_lines"], [4])
        self.assertEqual((col["min"], col["max"]), (1, 3))

    def test_short_column_drift_reported(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3")
        self.assertEqual(column(report, "n")["drift_lines"], [4])
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 4)

    def test_tie_goes_to_first_seen_type(self) -> None:
        report = profile_csv("n\nx\n1\n")
        col = column(report, "n")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["drift_lines"], [3])

    def test_int_counts_as_float_once_float_present(self) -> None:
        report = profile_csv("n\n1\n2\n3\n2.5\n")
        col = column(report, "n")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_lines"], [])

    def test_non_finite_and_underscore_numbers_are_strings(self) -> None:
        report = profile_csv("n\n1\n2\n3\nnan\n1_000\ninf\n")
        col = column(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["drift_lines"], [5, 6, 7])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-29\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["drift_lines"], [3])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cell_counts_as_null(self) -> None:
        report = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_blank_lines_skipped_but_line_numbers_kept(self) -> None:
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"]["ragged_rows"],
                         [{"line": 5, "expected": 2, "actual": 1}])

    def test_multiline_quoted_record_reports_start_line(self) -> None:
        report = profile_csv('a,b\n"x\ny",2\n1,2,3\n')
        self.assertEqual(report["anomalies"]["ragged_rows"],
                         [{"line": 4, "expected": 2, "actual": 3}])

    def test_no_ragged_rows_on_clean_input(self) -> None:
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_column_indices(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"],
                         [{"name": "id", "columns": [0, 2]}])

    def test_duplicate_detection_ignores_surrounding_space(self) -> None:
        report = profile_csv("id, id \n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"],
                         [{"name": "id", "columns": [0, 1]}])

    def test_duplicate_columns_still_profiled_by_position(self) -> None:
        report = profile_csv("id,id\n1,x\n2,y\n")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_no_duplicates_reported_when_unique(self) -> None:
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_high_null_column_listed(self) -> None:
        report = profile_csv("a,b,c\n1,,x\n2,,\n3,5,\n")
        self.assertEqual(report["anomalies"]["high_null_columns"], ["b", "c"])
        self.assertTrue(column(report, "b")["high_null"])
        self.assertFalse(column(report, "a")["high_null"])

    def test_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n3,y\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        strict = profile_csv(text, high_null_threshold=0.25)
        self.assertEqual(strict["anomalies"]["high_null_columns"], ["b"])

    def test_invalid_threshold_rejected(self) -> None:
        for bad in (-0.1, 1.5, float("nan"), True, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)


class TestTypeDriftLines(unittest.TestCase):
    def test_drift_entries_have_line_column_and_types(self) -> None:
        report = profile_csv("a,b\n1,2\nx,3\n4,y\n5,6\n")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": "a", "expected_type": "int", "actual_type": "string"},
                {"line": 4, "column": "b", "expected_type": "int", "actual_type": "string"},
            ],
        )

    def test_drift_sorted_by_line_then_column(self) -> None:
        report = profile_csv("a,b\n1,2\n2,y\n3,z\nq,w\n")
        lines = [(e["line"], e["column"]) for e in report["anomalies"]["type_drift"]]
        self.assertEqual(lines, [(2, "b"), (5, "a")])

    def test_drift_line_accounts_for_blank_lines(self) -> None:
        report = profile_csv("n\n1\n\n2\nx\n")
        self.assertEqual(column(report, "n")["drift_lines"], [5])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_string(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_only_blank_lines(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        col = column(report, "a")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertFalse(col["high_null"])
        self.assertIsNone(col["min"])

    def test_all_null_column_typed_string(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        col = column(report, "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)

    def test_non_string_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_bom_is_ignored(self) -> None:
        report = profile_csv("\ufeffa,b\n1,2\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


class TestIsoDates(unittest.TestCase):
    def test_iso_dates_recognised_with_bounds(self) -> None:
        report = profile_csv("d\n2024-01-15\n1999-12-31\n2010-06-01\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("1999-12-31", "2024-01-15"))
        self.assertEqual(col["drift_lines"], [])

    def test_non_iso_date_formats_are_drift(self) -> None:
        report = profile_csv("d\n2024-01-15\n15/01/2024\n2024-1-5\n2024-02-01\n")
        col = column(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["drift_lines"], [3, 4])

    def test_iso_datetime_is_not_iso_date(self) -> None:
        report = profile_csv("d\n2024-01-15\n2024-01-15T10:00:00\n")
        self.assertEqual(column(report, "d")["drift_lines"], [3])


class TestDialect(unittest.TestCase):
    def test_default_comma(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["dialect"],
                         {"delimiter": ",", "quotechar": '"'})

    def test_semicolon_detected(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n4;5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 3)

    def test_tab_detected(self) -> None:
        report = profile_csv("a\tb\n1\t2\n")
        self.assertEqual(report["dialect"]["delimiter"], "\t")

    def test_single_column_defaults_to_comma(self) -> None:
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")


class TestDeterminismAndJson(unittest.TestCase):
    TEXT = "id,name,id\n1,a,2\nx,b\n3,,4.5\n"

    def test_output_is_json_serialisable(self) -> None:
        report = profile_csv(self.TEXT)
        decoded = json.loads(json.dumps(report, sort_keys=True))
        self.assertEqual(decoded, report)

    def test_repeated_calls_identical(self) -> None:
        self.assertEqual(profile_csv(self.TEXT), profile_csv(self.TEXT))

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])

    def test_malformed_csv_raises_without_echoing_input(self) -> None:
        big = "x" * 200_000
        with self.assertRaises(ValueError) as ctx:
            profile_csv(f"a,b\n1,{big}\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn(big[:50], str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
