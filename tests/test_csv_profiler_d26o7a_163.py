import json
import unittest

from repo_ready.csv_profiler_d26o7a_163 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestInference(unittest.TestCase):
    def test_mixed_types_are_inferred_per_column(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.5,false,2024-03-04,beta\n"
            "3,3,TRUE,2023-12-31,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["inferred_type"], "int")
        self.assertEqual(_col(report, "f")["inferred_type"], "float")
        self.assertEqual(_col(report, "b")["inferred_type"], "bool")
        self.assertEqual(_col(report, "d")["inferred_type"], "iso_date")
        self.assertEqual(_col(report, "s")["inferred_type"], "string")
        self.assertEqual(report["type_drift"], [])

    def test_int_counts_as_float_once_column_holds_float(self):
        text = "v\n1\n2\n2.5\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "v")["inferred_type"], "float")
        self.assertEqual(report["type_drift"], [])

    def test_min_max_and_distinct_counts(self):
        text = "n,d,s\n5,2024-05-01,pear\n-2,2023-01-09,apple\n5,2024-02-29,pear\n"
        report = profile_csv(text)
        n = _col(report, "n")
        self.assertEqual((n["min"], n["max"]), (-2, 5))
        self.assertEqual(n["distinct_count"], 2)
        d = _col(report, "d")
        self.assertEqual((d["min"], d["max"]), ("2023-01-09", "2024-05-01"))
        s = _col(report, "s")
        self.assertEqual((s["min"], s["max"]), ("apple", "pear"))

    def test_null_rate_and_null_count(self):
        text = "a,b\n1,\n2,  \n3,x\n,y\n"
        report = profile_csv(text)
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertAlmostEqual(a["null_rate"], 0.25)
        b = _col(report, "b")
        self.assertEqual(b["null_count"], 2)
        self.assertAlmostEqual(b["null_rate"], 0.5)

    def test_non_finite_float_text_is_string(self):
        report = profile_csv("v\n1e999\n2e999\n")
        self.assertEqual(_col(report, "v")["inferred_type"], "string")
        json.dumps(report, allow_nan=False)


class TestDriftLines(unittest.TestCase):
    def test_short_column_drift_is_reported_with_line(self):
        report = profile_csv("x\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "x")["inferred_type"], "int")
        self.assertEqual(len(report["type_drift"]), 1)
        drift = report["type_drift"][0]
        self.assertEqual(drift["line"], 4)
        self.assertEqual(drift["value"], "x")
        self.assertEqual(drift["actual_type"], "string")
        self.assertEqual(drift["expected_type"], "int")

    def test_drift_lines_account_for_blank_lines_and_quoted_newlines(self):
        text = 'id,note\n1,"multi\nline"\n\n2,ok\nthree,ok\n'
        report = profile_csv(text)
        self.assertEqual([d["line"] for d in report["type_drift"]], [6])
        self.assertEqual(report["type_drift"][0]["value"], "three")

    def test_float_dominant_column_drifts_string_and_bool(self):
        report = profile_csv("v\n1.0\n2.0\nhello\ntrue\n")
        self.assertEqual(_col(report, "v")["inferred_type"], "float")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["type_drift"]],
            [(4, "hello"), (5, "true")],
        )

    def test_tie_goes_to_more_general_type(self):
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(_col(report, "v")["inferred_type"], "string")
        self.assertEqual([(d["line"], d["value"]) for d in report["type_drift"]], [(2, "1")])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cells_count_as_nulls(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(_col(report, "b")["inferred_type"], "int")


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names_reported_with_positions(self):
        report = profile_csv("id,name,id, name ,x\n1,a,2,b,3\n")
        self.assertEqual(
            report["duplicate_headers"],
            [
                {"name": "id", "positions": [1, 3]},
                {"name": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "x"])

    def test_no_duplicates_reports_empty_list(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_columns_use_threshold(self):
        text = "a,b,c\n1,,\n2,,x\n3,,\n"
        report = profile_csv(text, high_null_threshold=0.7)
        self.assertEqual(
            report["high_null_columns"],
            [{"name": "b", "position": 2, "null_rate": 1.0}],
        )
        report = profile_csv(text, high_null_threshold=0.6)
        self.assertEqual([c["name"] for c in report["high_null_columns"]], ["b", "c"])

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_iso_date(self):
        report = profile_csv("d\n2024-02-29\n1999-12-31\n")
        self.assertEqual(_col(report, "d")["inferred_type"], "iso_date")

    def test_impossible_or_non_iso_dates_are_strings(self):
        report = profile_csv("d\n2023-02-29\n01/02/2024\n2024-1-5\n")
        self.assertEqual(_col(report, "d")["inferred_type"], "string")
        self.assertEqual(report["type_drift"], [])

    def test_invalid_date_is_drift_in_date_column(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-03-01\n")
        self.assertEqual(_col(report, "d")["inferred_type"], "iso_date")
        self.assertEqual([(d["line"], d["value"]) for d in report["type_drift"]], [(3, "2024-02-30")])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text_yields_empty_profile(self):
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["ragged_rows"], [])

    def test_blank_lines_only_yields_empty_profile(self):
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertIsNone(report["header_line"])

    def test_header_only_columns_have_zero_rows(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["inferred_type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["high_null_columns"], [])

    def test_all_null_column_is_string_with_full_null_rate(self):
        report = profile_csv("a,b\n1,\n2,\n")
        b = _col(report, "b")
        self.assertEqual(b["inferred_type"], "string")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])

    def test_delimiter_detection_and_override(self):
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"]["delimiter"], ";")
        report = profile_csv("a|b\n1|2\n", delimiter=",")
        self.assertEqual(report["columns"][0]["name"], "a|b")

    def test_bom_is_stripped(self):
        self.assertEqual(profile_csv("\ufeffa,b\n1,2\n")["header"], ["a", "b"])


class TestReportShape(unittest.TestCase):
    def test_report_is_json_serializable_and_deterministic(self):
        text = "z,a,m\n1,x,2024-01-01\n2,y,\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])
        self.assertEqual([c["position"] for c in first["columns"]], [1, 2, 3])

    def test_non_string_input_is_rejected(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")


if __name__ == "__main__":
    unittest.main()
