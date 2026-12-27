import json
import unittest

from repo_ready.csv_profiler_d27o9b_178 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestTypeInference(unittest.TestCase):
    def test_pure_types_are_inferred(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "-7,.25,FALSE,1999-12-31,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_mixed_int_and_float_column_is_float(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_count"], 0)
        self.assertEqual(report["anomalies"]["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_int_column_without_float_is_int(self):
        col = _col(profile_csv("v\n1\n2\n3\n"), "v")
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))

    def test_drift_in_short_column_is_reported(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "n",
                    "index": 1,
                    "value": "x",
                    "type": "string",
                    "expected_type": "int",
                }
            ],
        )
        self.assertEqual(col["drift_count"], 1)
        self.assertEqual((col["min"], col["max"]), (1, 3))

    def test_majority_type_decides_and_minority_is_drift(self):
        report = profile_csv("c\n1.5\nabc\ndef\nghi\n")
        self.assertEqual(_col(report, "c")["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([d["line"] for d in drift], [2])
        self.assertEqual(drift[0]["type"], "float")

    def test_int_cells_are_not_drift_in_float_column(self):
        report = profile_csv("p\n1.5\n2\nx\n")
        self.assertEqual(_col(report, "p")["type"], "float")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "x")])

    def test_nonfinite_and_invalid_values_are_strings(self):
        report = profile_csv("v\nnan\ninf\n1e999\n2024-02-30\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["distinct_count"], 4)

    def test_null_rate_and_distinct_count(self):
        report = profile_csv("a,b\n1,\n,x\n  ,x\n2,y\n")
        a = _col(report, "a")
        b = _col(report, "b")
        self.assertEqual(a["null_count"], 2)
        self.assertAlmostEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual(b["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_are_reported_with_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_columns": 3, "actual_columns": 2},
                {"line": 4, "expected_columns": 3, "actual_columns": 4},
            ],
        )

    def test_missing_cells_of_short_row_count_as_nulls(self):
        report = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(_col(report, "a")["null_count"], 0)

    def test_extra_cells_do_not_create_columns(self):
        report = profile_csv("a,b\n1,2,3\n")
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(len(report["columns"]), 2)

    def test_ragged_line_numbers_account_for_multiline_fields(self):
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected_columns": 2, "actual_columns": 1}],
        )

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self):
        text = "a,b\n\n1,2\n\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 5, "expected_columns": 2, "actual_columns": 1}],
        )


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_are_reported(self):
        report = profile_csv("id,name,id,name,other\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "columns": [1, 3], "line": 1},
                {"name": "name", "columns": [2, 4], "line": 1},
            ],
        )

    def test_duplicate_columns_are_still_profiled_by_position(self):
        report = profile_csv("k,k\n1,x\n2,y\n")
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2])
        self.assertEqual(_col_at(report, 1)["type"], "int")
        self.assertEqual(_col_at(report, 2)["type"], "string")

    def test_unique_headers_report_nothing(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


def _col_at(report, index):
    return [c for c in report["columns"] if c["index"] == index][0]


class TestHighNullColumns(unittest.TestCase):
    def test_column_at_threshold_is_high_null(self):
        report = profile_csv("a,b\n1,\n2,\n", high_null_threshold=1.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [
            {"index": 2, "name": "b", "null_rate": 1.0}
        ])

    def test_default_threshold_flags_half_null_columns(self):
        report = profile_csv("a,b\n1,\n2,x\n3,\n4,y\n")
        names = [c["name"] for c in report["anomalies"]["high_null_columns"]]
        self.assertEqual(names, ["b"])

    def test_threshold_out_of_range_is_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_whitespace_and_blank_lines_only(self):
        report = profile_csv("\n\n  \n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_zero_rows_and_no_null_flags(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        for col in report["columns"]:
            self.assertEqual(col["null_rate"], 0.0)
            self.assertEqual(col["type"], "string")
            self.assertIsNone(col["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_null_column_has_no_bounds(self):
        col = _col(profile_csv("a,b\n1,\n2,\n"), "b")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_bom_is_ignored(self):
        report = profile_csv("\ufeffa,b\n1,2\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])


class TestIsoDates(unittest.TestCase):
    def test_iso_dates_are_typed_with_bounds(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-01-15\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-12-31")
        self.assertEqual(col["max"], "2024-03-01")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_impossible_date_is_not_iso_date(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(3, "2024-02-30")])

    def test_date_with_time_is_drift_in_date_column(self):
        report = profile_csv("d\n2024-01-01\n2024-01-02T10:00:00\n2024-01-03\n")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [3])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_dialect_is_detected(self):
        report = profile_csv("a;b;c\n1;2;3\n4;5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 3)

    def test_comma_dialect_is_default(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["dialect"]["delimiter"], ",")

    def test_explicit_delimiter_overrides_detection(self):
        report = profile_csv("a|b\n1,5|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(_col(report, "b")["type"], "int")

    def test_invalid_delimiter_is_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")

    def test_columns_are_in_header_order(self):
        report = profile_csv("z,m,a\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "m", "a"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_repeatable(self):
        text = "id,when,flag,amount\n1,2024-01-01,true,1.5\n2,,false,x\n3,2024-01-03\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_non_string_input_is_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
