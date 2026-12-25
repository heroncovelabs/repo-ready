import json
import unittest

from repo_ready.csv_profiler_d25o6a_090 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "-7,2e3,FALSE,2023-12-31,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("x\n1\n2.5\n3\n")
        column = _col(report, "x")
        self.assertEqual(column["type"], "float")
        self.assertEqual(column["drift_count"], 0)
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual(column["min"], 1.0)
        self.assertEqual(column["max"], 3.0)

    def test_int_column_bounds_and_distinct_counts(self):
        report = profile_csv("n\n5\n-2\n5\n\n9\n")
        column = _col(report, "n")
        self.assertEqual(column["type"], "int")
        self.assertEqual(column["min"], -2)
        self.assertEqual(column["max"], 9)
        self.assertEqual(column["distinct_count"], 3)
        self.assertEqual(column["non_null_count"], 4)

    def test_null_rates_and_null_count(self):
        report = profile_csv("a,b\n1,\n2,\n,\n4,x\n")
        a = _col(report, "a")
        b = _col(report, "b")
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(b["null_count"], 3)
        self.assertEqual(b["null_rate"], 0.75)
        self.assertEqual(b["type"], "string")
        self.assertEqual((b["min"], b["max"]), ("x", "x"))

    def test_bool_column_has_no_bounds(self):
        column = _col(profile_csv("f\ntrue\nfalse\n"), "f")
        self.assertEqual(column["type"], "bool")
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])

    def test_string_bounds_are_lexicographic(self):
        column = _col(profile_csv("s\nbanana\napple\ncherry\n"), "s")
        self.assertEqual((column["min"], column["max"]), ("apple", "cherry"))

    def test_whitespace_is_stripped_before_classification(self):
        column = _col(profile_csv("n\n 1 \n2\t\n"), "n")
        self.assertEqual(column["type"], "int")
        self.assertEqual(column["max"], 2)

    def test_non_finite_float_text_is_a_string(self):
        column = _col(profile_csv("v\n1.5\n1e400\n"), "v")
        self.assertEqual(column["type"], "float")
        self.assertEqual(column["max"], 1.5)
        self.assertEqual(len(profile_csv("v\n1e400\n2024\n")["anomalies"]["type_drift"]), 1)


class TestTypeDrift(unittest.TestCase):
    def test_short_column_drift_is_reported_with_line(self):
        report = profile_csv("c\n1\n2\nx\n3\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected"], "int")
        self.assertEqual(drift[0]["found"], "string")
        self.assertEqual(_col(report, "c")["drift_count"], 1)

    def test_majority_decides_even_when_minority_is_not_a_share_threshold(self):
        # Two strings against one int: the strings are the majority.
        report = profile_csv("c\nabc\n1\ndef\n")
        self.assertEqual(_col(report, "c")["type"], "string")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [3])

    def test_tie_goes_to_type_seen_first(self):
        report = profile_csv("c\n2024-01-01\nx\n")
        self.assertEqual(_col(report, "c")["type"], "iso_date")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)

    def test_drift_lines_account_for_blank_lines_and_multiline_fields(self):
        text = 'a,b\n1,"multi\nline"\n\n2,3\n'
        report = profile_csv(text)
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual((drift[0]["line"], drift[0]["column"]), (5, "b"))
        self.assertEqual(drift[0]["index"], 1)

    def test_drift_list_is_sorted_by_line_then_column(self):
        report = profile_csv("a,b\n1,x\nq,6\n7,8\n")
        lines = [(d["line"], d["index"]) for d in report["anomalies"]["type_drift"]]
        self.assertEqual(lines, [(2, 1), (3, 0)])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_are_reported_with_lines(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = report["anomalies"]["ragged_rows"]
        self.assertEqual(
            ragged,
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)

    def test_missing_trailing_cells_count_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["null_rate"], 0.5)

    def test_extra_cells_do_not_change_column_profile(self):
        report = profile_csv("a\n1\n2,zzz\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(report["column_count"], 1)
        self.assertEqual(len(report["anomalies"]["ragged_rows"]), 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_are_reported_with_indices(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "indices": [0, 2]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_unique_headers_report_nothing(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_columns_at_or_above_threshold_are_flagged(self):
        report = profile_csv("a,b,c\n1,,\n2,,x\n3,,\n4,y,z\n")
        flagged = report["anomalies"]["high_null_columns"]
        self.assertEqual([f["column"] for f in flagged], ["b", "c"])
        self.assertEqual(flagged[0]["null_rate"], 0.75)
        self.assertEqual(flagged[1]["null_rate"], 0.5)

    def test_threshold_is_configurable(self):
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"][0]["column"], "b")
        self.assertEqual(
            profile_csv(text, high_null_threshold=0.9)["anomalies"]["high_null_columns"],
            [],
        )

    def test_column_without_nulls_is_never_high_null(self):
        report = profile_csv("a\n1\n2\n", high_null_threshold=0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestISODates(unittest.TestCase):
    def test_valid_dates_are_iso_date_with_bounds(self):
        column = _col(profile_csv("d\n2024-03-01\n1999-12-31\n2024-02-29\n"), "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("1999-12-31", "2024-03-01"))

    def test_impossible_calendar_date_is_a_string(self):
        column = _col(profile_csv("d\n2024-01-01\n2024-02-30\n"), "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["drift_count"], 1)
        self.assertEqual(column["min"], "2024-01-01")

    def test_other_date_formats_are_not_iso_dates(self):
        report = profile_csv("d\n01/02/2024\n2024-01-02\n2024-01-03\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(report["anomalies"]["type_drift"][0]["value"], "01/02/2024")

    def test_date_with_time_is_drift_in_date_column(self):
        report = profile_csv("d\n2024-01-01\n2024-01-02T10:00:00\n2024-01-03\n")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertIsNone(report["header_line"])
        self.assertEqual(
            report["anomalies"],
            {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        )

    def test_blank_lines_only(self):
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_gives_zero_rate_columns(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["header_line"], 1)
        column = _col(report, "a")
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["null_rate"], 0.0)
        self.assertIsNone(column["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_null_column_is_typed_string(self):
        column = _col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["non_null_count"], 0)
        self.assertEqual(column["distinct_count"], 0)


class TestDialectAndValidation(unittest.TestCase):
    def test_delimiter_is_detected(self):
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 3)

    def test_explicit_delimiter_is_used(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(_col(report, "b")["type"], "int")

    def test_default_delimiter_is_comma(self):
        self.assertEqual(profile_csv("single\n1\n")["dialect"]["delimiter"], ",")

    def test_bad_arguments_are_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a\n1\n")
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n", high_null_threshold=1.5)


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serialisable_and_repeatable(self):
        text = "id,when,id,score\n1,2024-01-01,1,1.5\n2,,2,x\n3,2024-01-03\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
