import json
import unittest

from repo_ready.csv_profiler_d25o6a_103 import (
    classify_value,
    detect_delimiter,
    profile_csv,
)


def column(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


def anomalies_of(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_classify_each_type(self):
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e5"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("false"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("hello"), "string")

    def test_non_finite_and_invalid_values_are_strings(self):
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertEqual(classify_value("1e999"), "string")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("2024-13-01"), "string")

    def test_mixed_types_column_profiles_each_column(self):
        text = "id,score,active,name\n1,1.5,true,ann\n2,2,false,bob\n3,3.25,true,cy\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "id")["inferred_type"], "int")
        self.assertEqual(column(report, "score")["inferred_type"], "float")
        self.assertEqual(column(report, "active")["inferred_type"], "bool")
        self.assertEqual(column(report, "name")["inferred_type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2\n3\n2.5\n")
        col = column(report, "v")
        self.assertEqual(col["inferred_type"], "float")
        self.assertEqual(col["type_counts"], {"float": 4})
        self.assertEqual(anomalies_of(report, "type_drift"), [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_most_common_type_decides_and_others_drift(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        col = column(report, "n")
        self.assertEqual(col["inferred_type"], "int")
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, "n")])
        self.assertEqual(col["drift_count"], 1)

    def test_tie_breaks_by_fixed_type_order(self):
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(column(report, "n")["inferred_type"], "int")
        self.assertEqual(anomalies_of(report, "type_drift")[0]["line"], 3)

    def test_bounds_for_numeric_date_and_string(self):
        text = "n,d,s\n5,2024-03-01,pear\n-2,2023-12-31,apple\n9,2024-01-15,kiwi\n"
        report = profile_csv(text)
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (-2, 9))
        self.assertEqual(
            (column(report, "d")["min"], column(report, "d")["max"]),
            ("2023-12-31", "2024-03-01"),
        )
        self.assertEqual((column(report, "s")["min"], column(report, "s")["max"]), ("apple", "pear"))

    def test_bool_column_has_no_bounds(self):
        report = profile_csv("b\ntrue\nfalse\n")
        self.assertIsNone(column(report, "b")["min"])
        self.assertIsNone(column(report, "b")["max"])

    def test_null_rate_and_distinct_counts(self):
        report = profile_csv("a,b\n1,x\n,x\n2,\n,y\n")
        a = column(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        b = column(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)


class TestAnomalies(unittest.TestCase):
    def test_ragged_short_row_reports_exact_line(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [3, 4])
        self.assertEqual(ragged[0]["detail"], {"expected": 3, "actual": 2})
        self.assertEqual(ragged[1]["detail"], {"expected": 3, "actual": 4})

    def test_ragged_short_row_counts_missing_cells_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_ragged_row_line_is_physical_line_across_multiline_field(self):
        text = 'a,b\n"x\ny",1\n3\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in anomalies_of(report, "ragged_row")], [4])

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self):
        report = profile_csv("a,b\n\n1\n")
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [3])
        self.assertEqual(report["row_count"], 1)

    def test_duplicate_header_names_reported_at_header_line(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        dup = anomalies_of(report, "duplicate_header")
        self.assertEqual(len(dup), 1)
        self.assertEqual(dup[0]["line"], 1)
        self.assertEqual(dup[0]["column"], "id")
        self.assertEqual(dup[0]["detail"], {"occurrences": 2, "indexes": [0, 2]})
        self.assertEqual(report["column_count"], 3)

    def test_duplicate_header_line_after_blank_line(self):
        report = profile_csv("\nx,x\n1,2\n")
        self.assertEqual(anomalies_of(report, "duplicate_header")[0]["line"], 2)

    def test_high_null_column_flagged_at_threshold(self):
        report = profile_csv("a,b\n1,\n2,\n3,z\n", high_null_threshold=0.5)
        high = anomalies_of(report, "high_null")
        self.assertEqual([a["column"] for a in high], ["b"])
        self.assertIsNone(high[0]["line"])
        self.assertTrue(column(report, "b")["high_null"])
        self.assertFalse(column(report, "a")["high_null"])

    def test_high_null_threshold_is_configurable(self):
        report = profile_csv("a\n1\n\n", high_null_threshold=0.9)
        self.assertEqual(anomalies_of(report, "high_null"), [])

    def test_type_drift_reports_exact_line_with_multiline_cell(self):
        text = 'v,w\n1,a\n2,b\n3,"multi\nline"\nx,c\n'
        report = profile_csv(text)
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([a["line"] for a in drift], [6])
        self.assertEqual(drift[0]["detail"], {"value_type": "string", "column_type": "int"})

    def test_drift_in_short_column_is_reported(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual([a["line"] for a in anomalies_of(report, "type_drift")], [4])

    def test_iso_date_column_with_drift(self):
        report = profile_csv("d\n2024-01-01\n2024-02-01\n2024-02-30\n")
        self.assertEqual(column(report, "d")["inferred_type"], "iso_date")
        self.assertEqual([a["line"] for a in anomalies_of(report, "type_drift")], [4])

    def test_anomalies_sorted_by_line(self):
        report = profile_csv("a,a\n1,2,3\nx\n")
        lines = [a["line"] for a in report["anomalies"] if a["line"] is not None]
        self.assertEqual(lines, sorted(lines))


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["anomalies"], [])

    def test_only_blank_lines(self):
        report = profile_csv("\n\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        a = column(report, "a")
        self.assertEqual(a["null_rate"], 0.0)
        self.assertEqual(a["inferred_type"], "string")
        self.assertIsNone(a["min"])
        self.assertFalse(a["high_null"])

    def test_all_null_column(self):
        report = profile_csv("a,b\n,1\n,2\n")
        a = column(report, "a")
        self.assertEqual(a["null_rate"], 1.0)
        self.assertEqual(a["distinct_count"], 0)
        self.assertTrue(a["high_null"])


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_infer_iso_date(self):
        report = profile_csv("d\n2024-01-31\n2000-02-29\n1999-12-31\n")
        self.assertEqual(column(report, "d")["inferred_type"], "iso_date")
        self.assertEqual(anomalies_of(report, "type_drift"), [])

    def test_non_iso_dates_are_strings(self):
        report = profile_csv("d\n01/02/2024\n2024/01/02\n20240102\n")
        self.assertEqual(column(report, "d")["inferred_type"], "string")

    def test_impossible_calendar_date_is_drift(self):
        report = profile_csv("d\n2024-01-01\n2023-02-29\n")
        self.assertEqual(column(report, "d")["inferred_type"], "iso_date")
        self.assertEqual([a["line"] for a in anomalies_of(report, "type_drift")], [3])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_detects_semicolon_dialect(self):
        report = profile_csv("a;b;c\n1;2;3\n4;5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 3)

    def test_detect_delimiter_defaults_to_comma(self):
        self.assertEqual(detect_delimiter("just one column\n"), ",")

    def test_explicit_delimiter_overrides_detection(self):
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["column_count"], 2)

    def test_report_is_json_serializable_and_repeatable(self):
        text = "id,when,flag\n1,2024-01-01,true\n2,2024-01-02,false\n,2024-01-03,\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        json.dumps(first)

    def test_columns_follow_header_order(self):
        report = profile_csv("zeta,alpha,mid\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["zeta", "alpha", "mid"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_malformed_csv_raises_value_error(self):
        with self.assertRaises(ValueError):
            profile_csv('a,b\n"unterminated\n')


if __name__ == "__main__":
    unittest.main()
