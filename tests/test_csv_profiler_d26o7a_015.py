import json
import unittest

from repo_ready.csv_profiler_d26o7a_015 import detect_delimiter, profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,apple\n-3,2.25,False,2023-12-31,pear\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual((_col(report, "i")["min"], _col(report, "i")["max"]), (-3, 1))
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual((_col(report, "f")["min"], _col(report, "f")["max"]), (1.5, 2.25))
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertIsNone(_col(report, "b")["min"])
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "d")["min"], "2023-12-31")
        self.assertEqual(_col(report, "d")["max"], "2024-01-02")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(_col(report, "s")["min"], "apple")
        self.assertEqual(_col(report, "s")["max"], "pear")

    def test_mixed_types_int_counts_as_float_once_float_present(self):
        report = profile_csv("v\n1\n2\n2.5\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_count"], 0)
        self.assertEqual(report["findings"]["type_drift"], [])
        self.assertEqual(col["max"], 2.5)

    def test_int_column_drift_reported_with_line_in_short_column(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        col = _col(report, "n")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["drift_count"], 1)
        drift = report["findings"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["value"], "x")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(drift[0]["actual_type"], "string")
        self.assertEqual((col["min"], col["max"]), (1, 3))

    def test_drift_lines_account_for_blank_and_quoted_multiline_records(self):
        text = 'a,b\n\n1,"x\ny"\n2,3\nbad,4\n'
        report = profile_csv(text)
        drift = report["findings"]["type_drift"]
        # "x\ny" starts on line 3 and is the only non-int cell in column b;
        # "bad" on line 6 is the non-int cell of column a after the multi-line record.
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(3, 2), (6, 1)])
        self.assertEqual(report["row_count"], 3)

    def test_most_common_type_wins_over_first_cell(self):
        report = profile_csv("c\nx\n1\n2\n3\n")
        col = _col(report, "c")
        self.assertEqual(col["type"], "int")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [2])

    def test_tie_goes_to_first_seen_type(self):
        report = profile_csv("c\n1\nx\n")
        self.assertEqual(_col(report, "c")["type"], "int")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [3])

    def test_null_rate_distinct_and_all_null_column(self):
        report = profile_csv("a,b\n1,\n,\n1,\n2,\n")
        a = _col(report, "a")
        b = _col(report, "b")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual(b["type"], "string")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(b["distinct_count"], 0)
        self.assertIsNone(b["min"])

    def test_high_null_columns(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.5)
        self.assertEqual(
            report["findings"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.666667}],
        )
        self.assertEqual(profile_csv("a\n1\n\n")["findings"]["high_null_columns"], [])

    def test_high_null_threshold_is_strict(self):
        report = profile_csv("a,b\n1,\n2,x\n", high_null_threshold=0.5)
        self.assertEqual(report["findings"]["high_null_columns"], [])


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_iso_date(self):
        report = profile_csv("d\n2024-02-29\n1999-12-31\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_impossible_calendar_date_is_string(self):
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = report["findings"]["type_drift"]
        self.assertEqual([(d["line"], d["actual_type"]) for d in drift], [(2, "string")])

    def test_slash_dates_are_not_iso(self):
        report = profile_csv("d\n2024/01/01\n2024/01/02\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_date_drift_reported(self):
        report = profile_csv("d\n2024-01-01\n2024-01-02\nlater\n")
        self.assertEqual(
            report["findings"]["type_drift"],
            [{"line": 4, "column": 1, "value": "later",
              "expected_type": "iso_date", "actual_type": "string"}],
        )


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["findings"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 4, "expected_fields": 3, "actual_fields": 4},
            ],
        )

    def test_ragged_rows_excluded_from_statistics(self):
        report = profile_csv("a,b\n1,2\n9\nx,y,z\n3,4\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_col(report, "a")["max"], 3)
        self.assertEqual(report["findings"]["type_drift"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_names_reported_with_columns(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["findings"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3], "line": 1}],
        )
        self.assertEqual(report["header"], ["id", "name", "id"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])

    def test_duplicate_detection_ignores_surrounding_space(self):
        report = profile_csv("a, a \n1,2\n")
        self.assertEqual(report["findings"]["duplicate_headers"][0]["columns"], [1, 2])

    def test_unique_headers_have_no_findings(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["findings"]["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_string(self):
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_only_blank_lines(self):
        report = profile_csv("\n\n  \n")
        self.assertEqual(report["columns"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(_col(report, "a")["type"], "string")

    def test_invalid_arguments(self):
        with self.assertRaises(TypeError):
            profile_csv(None)
        with self.assertRaises(TypeError):
            profile_csv("a\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n", high_null_threshold=1.5)


class TestDialectAndDeterminism(unittest.TestCase):
    def test_detects_semicolon_and_tab_and_pipe(self):
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n1\t2\n"), "\t")
        self.assertEqual(detect_delimiter("a|b|c\n"), "|")
        self.assertEqual(detect_delimiter("single\n"), ",")

    def test_explicit_delimiter_overrides_detection(self):
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])

    def test_report_is_json_serialisable_and_repeatable(self):
        text = "id,when,ok\n1,2024-01-01,true\n2,2024-01-02,false\nx,bad,\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual([c["index"] for c in first["columns"]], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
