import json
import unittest

from repo_ready.csv_profiler_d26o8b_103 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "-2,2,False,2023-12-31,beta\n"
            "3,,TRUE,2024-06-30,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["i", "f", "b", "d", "s"])
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_bounds_and_distinct_counts(self):
        text = "n,f,s\n3,1.5,pear\n-1,2.25,apple\n10,,pear\n"
        report = profile_csv(text)
        n = _col(report, "n")
        self.assertEqual((n["min"], n["max"]), (-1, 10))
        self.assertEqual(n["distinct_count"], 3)
        f = _col(report, "f")
        self.assertEqual((f["min"], f["max"]), (1.5, 2.25))
        self.assertEqual(f["distinct_count"], 2)
        s = _col(report, "s")
        self.assertEqual((s["min"], s["max"]), ("apple", "pear"))
        self.assertEqual(s["distinct_count"], 2)

    def test_int_and_float_mix_is_float(self):
        report = profile_csv("x\n1\n2.5\n")
        self.assertEqual(_col(report, "x")["type"], "float")
        self.assertEqual(report["type_drift_rows"], [])

    def test_bool_has_no_bounds(self):
        report = profile_csv("b\ntrue\nfalse\n")
        self.assertEqual((_col(report, "b")["min"], _col(report, "b")["max"]), (None, None))

    def test_digits_are_int_not_bool(self):
        report = profile_csv("v\n1\n0\n")
        self.assertEqual(_col(report, "v")["type"], "int")

    def test_non_finite_and_bad_dates_are_strings(self):
        report = profile_csv("a,b\nnan,2024-02-30\ninf,2024-13-01\n")
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(_col(report, "b")["type"], "string")

    def test_dominant_type_drift(self):
        text = "n\n1\n2\nx\n4\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["type_drift_rows"],
            [{"line": 4, "column": "n", "value": "x", "type": "string", "expected_type": "int"}],
        )

    def test_string_column_has_no_drift(self):
        report = profile_csv("s\nabc\n1\n2024-01-01\n")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["type_drift_rows"], [])


class TestNulls(unittest.TestCase):
    def test_null_rates(self):
        report = profile_csv("a,b\n1,\n2,  \n,x\n4,y\n")
        self.assertEqual(_col(report, "a")["null_count"], 1)
        self.assertEqual(_col(report, "a")["null_rate"], 0.25)
        self.assertEqual(_col(report, "b")["null_count"], 2)
        self.assertEqual(_col(report, "b")["null_rate"], 0.5)

    def test_high_null_columns_default_threshold(self):
        report = profile_csv("a,b,c\n1,,\n2,,x\n3,,y\n")
        self.assertEqual(report["high_null_columns"], ["b"])

    def test_custom_threshold(self):
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(profile_csv(text, high_null_threshold=0.4)["high_null_columns"], ["b"])
        self.assertEqual(profile_csv(text, high_null_threshold=0.5)["high_null_columns"], [])
        self.assertEqual(profile_csv(text, high_null_threshold=1.0)["high_null_columns"], [])

    def test_all_null_column_is_string_without_bounds(self):
        report = profile_csv("a,b\n1,\n2,\n")
        b = _col(report, "b")
        self.assertEqual(b["type"], "string")
        self.assertEqual((b["min"], b["max"]), (None, None))
        self.assertEqual(b["distinct_count"], 0)
        self.assertEqual(b["null_rate"], 1.0)


class TestRaggedRowsAndDuplicateHeaders(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_col(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_uses_start_line(self):
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_duplicate_headers(self):
        report = profile_csv("a,b,a,c,b,a\n1,2,3,4,5,6\n")
        self.assertEqual(report["duplicate_headers"], ["a", "b"])
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "a", "c", "b", "a"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4, 5])

    def test_no_duplicate_headers(self):
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(
            profile_csv(""),
            {
                "row_count": 0,
                "columns": [],
                "duplicate_headers": [],
                "ragged_rows": [],
                "high_null_columns": [],
                "type_drift_rows": [],
            },
        )

    def test_blank_lines_only(self):
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(report["high_null_columns"], [])


class TestIsoDates(unittest.TestCase):
    def test_iso_dates_bounds(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-02-29\n")
        d = _col(report, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(d["distinct_count"], 3)

    def test_invalid_calendar_date_is_string(self):
        report = profile_csv("d\n2024-01-01\n2023-02-29\n2024-01-03\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(
            report["type_drift_rows"],
            [{"line": 3, "column": "d", "value": "2023-02-29", "type": "string", "expected_type": "iso_date"}],
        )

    def test_tied_date_and_string_resolve_to_string(self):
        report = profile_csv("d\n2024-01-01\n2023-02-29\n")
        self.assertEqual(_col(report, "d")["type"], "string")
        self.assertEqual(report["type_drift_rows"], [])

    def test_date_drift_line(self):
        report = profile_csv("d\n2024-01-01\n01/02/2024\n2024-01-03\n")
        self.assertEqual(
            report["type_drift_rows"],
            [{"line": 3, "column": "d", "value": "01/02/2024", "type": "string", "expected_type": "iso_date"}],
        )


class TestDeterminismAndOptions(unittest.TestCase):
    def test_json_serializable_and_deterministic(self):
        text = "b,a\n1,x\n2,y\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in profile_csv(text)["columns"]], ["b", "a"])

    def test_custom_delimiter(self):
        report = profile_csv("a;b\n1;2\n3\n", delimiter=";")
        self.assertEqual(report["ragged_rows"], [{"line": 3, "expected": 2, "actual": 1}])

    def test_crlf_line_numbers(self):
        report = profile_csv("a,b\r\n1,2\r\n3\r\n")
        self.assertEqual(report["ragged_rows"], [{"line": 3, "expected": 2, "actual": 1}])

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            profile_csv(None)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold="0.5")
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold=True)

    def test_value_errors(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)


if __name__ == "__main__":
    unittest.main()
