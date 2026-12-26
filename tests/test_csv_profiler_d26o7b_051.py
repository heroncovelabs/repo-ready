import json
import unittest

from repo_ready.csv_profiler_d26o7b_051 import profile_csv, sniff_delimiter


def col(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_int_column(self) -> None:
        r = profile_csv("n\n1\n2\n3\n")
        c = col(r, "n")
        self.assertEqual(c["inferred_type"], "int")
        self.assertEqual((c["min"], c["max"]), (1, 3))
        self.assertEqual(c["distinct_count"], 3)
        self.assertEqual(c["null_count"], 0)

    def test_int_counts_as_float_once_float_present(self) -> None:
        r = profile_csv("v\n1\n2\n2.5\n")
        c = col(r, "v")
        self.assertEqual(c["inferred_type"], "float")
        self.assertEqual(c["drift_count"], 0)
        self.assertEqual((c["min"], c["max"]), (1.0, 2.5))
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_bool_column(self) -> None:
        c = col(profile_csv("b\ntrue\nFALSE\nTrue\n"), "b")
        self.assertEqual(c["inferred_type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_string_column_bounds(self) -> None:
        c = col(profile_csv("s\nbanana\napple\ncherry\n"), "s")
        self.assertEqual(c["inferred_type"], "string")
        self.assertEqual((c["min"], c["max"]), ("apple", "cherry"))

    def test_drift_in_short_column_is_reported(self) -> None:
        r = profile_csv("x\n1\n2\nx\n3\n")
        self.assertEqual(col(r, "x")["inferred_type"], "int")
        self.assertEqual(
            r["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "x",
                    "index": 1,
                    "expected_type": "int",
                    "actual_type": "string",
                    "value": "x",
                }
            ],
        )

    def test_majority_type_wins_over_minority(self) -> None:
        r = profile_csv("m\nabc\n1\n2\n3\n")
        self.assertEqual(col(r, "m")["inferred_type"], "int")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [2])

    def test_tie_goes_to_more_general_type(self) -> None:
        r = profile_csv("t\n1\nabc\n")
        self.assertEqual(col(r, "t")["inferred_type"], "string")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [2])

    def test_non_finite_and_malformed_numbers_are_strings(self) -> None:
        c = col(profile_csv("f\n1.5\n2.5\n3.5\n1e999\nnan\n"), "f")
        self.assertEqual(c["inferred_type"], "float")
        self.assertEqual(c["drift_count"], 2)

    def test_non_finite_values_are_not_numeric(self) -> None:
        c = col(profile_csv("f\n1e999\n1.5\n"), "f")
        self.assertEqual(c["inferred_type"], "string")

    def test_nulls_and_distinct_counts(self) -> None:
        r = profile_csv("a,b\n1,x\n ,y\n1,z\n2,w\n")
        c = col(r, "a")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["null_rate"], 0.25)
        self.assertEqual(c["distinct_count"], 2)
        self.assertEqual(r["row_count"], 4)


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_line(self) -> None:
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            r["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_columns": 3, "actual_columns": 2},
                {"line": 4, "expected_columns": 3, "actual_columns": 4},
            ],
        )

    def test_missing_cells_count_as_nulls(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(col(r, "b")["null_count"], 1)
        self.assertEqual(col(r, "a")["null_count"], 0)

    def test_extra_cells_are_ignored_for_profiling(self) -> None:
        r = profile_csv("a\n1\n2,zzz\n")
        self.assertEqual(col(r, "a")["inferred_type"], "int")
        self.assertEqual(col(r, "a")["drift_count"], 0)

    def test_line_numbers_account_for_quoted_multiline_fields(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_blank_lines_are_skipped_but_counted_for_lines(self) -> None:
        r = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported(self) -> None:
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 1}],
        )

    def test_duplicate_columns_still_profiled_by_position(self) -> None:
        r = profile_csv("id,name,id\n1,a,2\n3,b,4\n")
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id"])
        self.assertEqual([c["index"] for c in r["columns"]], [1, 2, 3])

    def test_unique_headers_not_reported(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_column_above_threshold_reported(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            r["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 2, "null_rate": 0.666667}],
        )

    def test_threshold_is_strict_and_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        r = profile_csv(text, null_threshold=0.25)
        self.assertEqual([h["column"] for h in r["anomalies"]["high_null_columns"]], ["b"])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        r = profile_csv("")
        self.assertIsNone(r["header_line"])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_whitespace_only_text(self) -> None:
        self.assertEqual(profile_csv("\n\n  \n")["columns"], [])

    def test_header_only(self) -> None:
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["column_count"], 2)
        self.assertEqual(col(r, "a")["null_rate"], 0.0)
        self.assertEqual(col(r, "a")["inferred_type"], "string")

    def test_all_null_column(self) -> None:
        c = col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(c["null_count"], 2)
        self.assertEqual(c["distinct_count"], 0)
        self.assertIsNone(c["min"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self) -> None:
        c = col(profile_csv("d\n2024-01-02\n2023-12-31\n"), "d")
        self.assertEqual(c["inferred_type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-01-02"))

    def test_invalid_calendar_date_is_string(self) -> None:
        c = col(profile_csv("d\n2024-02-30\n2024-01-02\n2024-03-03\n"), "d")
        self.assertEqual(c["inferred_type"], "iso_date")
        self.assertEqual(c["drift_count"], 1)

    def test_non_iso_date_formats_are_drift(self) -> None:
        r = profile_csv("d\n2024-01-02\n2024-01-03\n02/01/2024\n")
        self.assertEqual(r["anomalies"]["type_drift"][0]["line"], 4)
        self.assertEqual(r["anomalies"]["type_drift"][0]["actual_type"], "string")


class TestDialectAndReport(unittest.TestCase):
    def test_sniffs_semicolon_and_tab(self) -> None:
        self.assertEqual(sniff_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(sniff_delimiter("a\tb\n1\t2\n"), "\t")
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")

    def test_explicit_delimiter_and_invalid_delimiter(self) -> None:
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["column_count"], 2)
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter="ab")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "z,a,m\n1,x,2020-01-01\n,y,bad\n3,z\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in first["columns"]], [1, 2, 3])

    def test_drift_list_sorted_by_line_then_column(self) -> None:
        r = profile_csv("a,b\n1,2\n3,4\n5,6\nx,y\nq,2\n")
        keys = [(d["line"], d["index"]) for d in r["anomalies"]["type_drift"]]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(keys, [(5, 1), (5, 2), (6, 1)])

    def test_malformed_csv_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv('a\n"' + "x" * 200_000 + '"\n')


if __name__ == "__main__":
    unittest.main()
