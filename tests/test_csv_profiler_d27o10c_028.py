import json
import unittest

from repo_ready.csv_profiler_d27o10c_028 import profile_csv


def _column(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.5,False,2024-01-03,beta\n"
            "3,3.5,TRUE,2024-01-04,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(_column(report, "i")["type"], "int")
        self.assertEqual(_column(report, "f")["type"], "float")
        self.assertEqual(_column(report, "b")["type"], "bool")
        self.assertEqual(_column(report, "d")["type"], "iso_date")
        self.assertEqual(_column(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2.5\n3\n")
        column = _column(report, "v")
        self.assertEqual(column["type"], "float")
        self.assertEqual(column["drift_count"], 0)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_majority_type_wins_and_minority_is_drift_with_line(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(_column(report, "v")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "v",
                    "index": 1,
                    "value": "x",
                    "observed_type": "string",
                    "expected_type": "int",
                }
            ],
        )

    def test_short_column_still_reports_drift(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "x")])

    def test_string_dominant_column_reports_numeric_cells_as_drift(self):
        report = profile_csv("v\nalpha\nbeta\n7\n")
        self.assertEqual(_column(report, "v")["type"], "string")
        self.assertEqual(
            [(d["line"], d["observed_type"]) for d in report["anomalies"]["type_drift"]],
            [(4, "int")],
        )

    def test_tie_goes_to_type_seen_first(self):
        report = profile_csv("v\nx\n1\n")
        self.assertEqual(_column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)

    def test_null_rate_distinct_and_bounds(self):
        report = profile_csv("n,s\n4,b\n,a\n2,b\n 9 ,\n")
        n = _column(report, "n")
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], 0.25)
        self.assertEqual(n["distinct_count"], 3)
        self.assertEqual((n["min"], n["max"]), (2, 9))
        s = _column(report, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))

    def test_bool_bounds_are_json_booleans(self):
        report = profile_csv("b\ntrue\nfalse\n")
        column = _column(report, "b")
        self.assertEqual((column["min"], column["max"]), (False, True))
        json.dumps(report)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_typed_and_bounded(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-02-29\n")
        column = _column(report, "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_impossible_calendar_date_is_string_not_iso_date(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        self.assertEqual(_column(report, "d")["type"], "iso_date")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(3, "2024-02-30")])

    def test_non_iso_date_formats_are_not_iso_dates(self):
        report = profile_csv("d\n01/02/2024\n03/04/2024\n")
        self.assertEqual(_column(report, "d")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_report_exact_physical_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_blank_lines_do_not_shift_line_numbers(self):
        text = "a,b\n1,2\n\n3\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 2, "actual": 1}],
        )
        self.assertEqual(report["row_count"], 2)

    def test_all_empty_fields_row_is_data_not_blank(self):
        report = profile_csv("a,b\n1,2\n,\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_column(report, "a")["null_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"], [])

    def test_line_number_after_multiline_quoted_field(self):
        text = 'a,b\n"x\ny",1\n3\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 2, "actual": 1}],
        )


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_are_reported_with_positions(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "lines": [1]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_unique_headers_report_nothing(self):
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["anomalies"]["duplicate_headers"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_high_null_column_reported_with_rate(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 2, "null_rate": 0.666667}],
        )

    def test_threshold_is_strict_and_configurable(self):
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        report = profile_csv(text, high_null_threshold=0.4)
        self.assertEqual(
            [c["column"] for c in report["anomalies"]["high_null_columns"]], ["b"]
        )

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(
            report["anomalies"],
            {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        )

    def test_only_blank_lines(self):
        report = profile_csv("\n\n\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])

    def test_header_only_has_zero_rows_and_string_columns(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        for column in report["columns"]:
            self.assertEqual(column["type"], "string")
            self.assertEqual(column["null_rate"], 0.0)
            self.assertIsNone(column["min"])
            self.assertIsNone(column["max"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_all_null_column(self):
        report = profile_csv("a,b\n1,\n2,\n")
        column = _column(report, "b")
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["null_rate"], 1.0)
        self.assertEqual(column["distinct_count"], 0)
        self.assertIsNone(column["min"])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_dialect_is_sniffed(self):
        report = profile_csv("a;b;c\n1;2;3\n4;5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 3)

    def test_explicit_delimiter_overrides_sniffing(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")

    def test_utf8_bom_is_stripped_from_first_header(self):
        report = profile_csv("\ufeffid,name\n1,a\n")
        self.assertEqual(report["columns"][0]["name"], "id")

    def test_columns_follow_header_order(self):
        report = profile_csv("z,m,a\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "m", "a"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_repeatable(self):
        text = "a,b\n1,2024-01-01\nx,bad\n\n3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_invalid_delimiter_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=",,")


if __name__ == "__main__":
    unittest.main()
