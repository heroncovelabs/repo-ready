import json
import unittest

from repo_ready.csv_profiler_d25o6a_115 import detect_delimiter, profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_infers_each_column_type(self) -> None:
        text = "a,b,c,d,e\n1,1.5,true,2024-01-02,x\n2,2.5,false,2024-01-03,y\n"
        report = profile_csv(text)
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        text = "v\n1\n2\n3.5\n"
        report = profile_csv(text)
        col = column(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual((col["min"], col["max"]), (1.0, 3.5))

    def test_most_common_type_decides_and_others_are_drift(self) -> None:
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(column(report, "v")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "v",
                    "column_index": 0,
                    "expected_type": "int",
                    "actual_type": "string",
                    "value": "x",
                }
            ],
        )

    def test_drift_reported_in_short_column(self) -> None:
        report = profile_csv("v\n1\n2\nx\n")
        self.assertEqual(column(report, "v")["type"], "int")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([d["line"] for d in drift], [4])
        self.assertEqual(drift[0]["value"], "x")

    def test_tie_between_types_resolves_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [2])

    def test_null_rate_distinct_count_and_bounds(self) -> None:
        text = "n,s\n5,b\n,a\n3,b\n,\n"
        report = profile_csv(text)
        n = column(report, "n")
        self.assertEqual(n["null_count"], 2)
        self.assertEqual(n["null_rate"], 0.5)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (3, 5))
        s = column(report, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_bool_column_has_no_bounds(self) -> None:
        col = column(profile_csv("flag\nTrue\nfalse\n"), "flag")
        self.assertEqual(col["type"], "bool")
        self.assertEqual((col["min"], col["max"]), (None, None))

    def test_nan_and_inf_stay_strings(self) -> None:
        report = profile_csv("v\n1.0\nnan\ninf\n")
        self.assertEqual(column(report, "v")["type"], "string")

    def test_all_null_column_is_string_with_full_null_rate(self) -> None:
        col = column(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual((col["min"], col["max"]), (None, None))


class TestRaggedRows(unittest.TestCase):
    def test_reports_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cell_counts_as_null_and_extra_is_ignored(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,9\n")
        b = column(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["type"], "int")
        self.assertEqual(report["row_count"], 3)

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        text = "a,b\n\n1\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 3, "expected": 2, "actual": 1}])

    def test_line_number_of_multiline_quoted_record_is_its_start(self) -> None:
        text = 'a,b\n"x\ny",2\nq\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_reports_duplicate_names_with_all_columns(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [0, 2], "line": 1}],
        )

    def test_duplicate_columns_are_kept_in_column_order(self) -> None:
        report = profile_csv("x,x\n1,2\n")
        self.assertEqual([(c["index"], c["name"]) for c in report["columns"]], [(0, "x"), (1, "x")])

    def test_no_duplicates_reports_empty_list(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["duplicate_headers"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_reports_columns_at_or_above_threshold(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.6)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"name": "b", "column_index": 1, "null_rate": 0.666667}],
        )

    def test_threshold_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_string(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_whitespace_and_blank_lines_only(self) -> None:
        report = profile_csv("\n\n   \n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_zero_rows_and_no_drift(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_iso_date(self) -> None:
        col = column(profile_csv("d\n2024-02-29\n2023-12-31\n"), "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))

    def test_impossible_date_is_string_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n2023-02-30\n2024-01-02\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(drift[0]["line"], 3)
        self.assertEqual(drift[0]["actual_type"], "string")

    def test_slash_dates_are_not_iso(self) -> None:
        self.assertEqual(column(profile_csv("d\n01/02/2024\n03/04/2024\n"), "d")["type"], "string")


class TestDelimiterAndDeterminism(unittest.TestCase):
    def test_detects_semicolon_and_tab(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n1\t2\n"), "\t")

    def test_single_column_defaults_to_comma(self) -> None:
        self.assertEqual(detect_delimiter("a\n1\n2\n"), ",")
        self.assertEqual(profile_csv("a\n1\n")["dialect"], {"delimiter": ","})

    def test_explicit_delimiter_overrides_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["header"], ["a", "b"])

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv("z,m,a\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "m", "a"])

    def test_report_is_json_serializable_and_repeatable(self) -> None:
        text = "id,when,score,flag\n1,2024-01-01,1.5,true\n2,,2,false\n3,x\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
