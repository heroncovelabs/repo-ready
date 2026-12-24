import datetime as dt
import json
import unittest

from repo_ready.csv_profiler_m23_b09 import DEFAULT_HIGH_NULL_THRESHOLD, profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestMixedTypes(unittest.TestCase):
    def test_infers_each_type(self):
        text = (
            "i,f,b,d,s\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "-7,2e3,FALSE,2023-12-31,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["issues"], [])

    def test_int_and_float_widen_to_float(self):
        report = profile_csv("x\n1\n2.5\n")
        col = _col(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 2.5)
        self.assertIsInstance(col["min"], float)

    def test_mixed_unrelated_types_are_string(self):
        report = profile_csv("x\n1\nabc\n")
        self.assertEqual(_col(report, "x")["type"], "string")

    def test_null_rate_distinct_and_bounds(self):
        text = "n,s\n3,b\n,a\n1,b\n  ,c\n"
        report = profile_csv(text)
        n = _col(report, "n")
        self.assertEqual(n["null_count"], 2)
        self.assertEqual(n["null_rate"], 0.5)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (1, 3))
        s = _col(report, "s")
        self.assertEqual(s["null_count"], 0)
        self.assertEqual(s["distinct_count"], 3)
        self.assertEqual((s["min"], s["max"]), ("a", "c"))

    def test_iso_dates_bounds_and_invalid_dates(self):
        report = profile_csv("d\n2024-02-29\n2023-01-01\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-01-01")
        self.assertEqual(col["max"], "2024-02-29")

        invalid = profile_csv("d\n2024-13-01\n2024-01-01\n")
        self.assertEqual(_col(invalid, "d")["type"], "string")

    def test_bool_bounds(self):
        col = _col(profile_csv("b\ntrue\nfalse\n"), "b")
        self.assertEqual((col["min"], col["max"]), (False, True))

    def test_non_finite_and_huge_numbers_are_strings(self):
        report = profile_csv("x\nnan\ninf\n1e400\n")
        self.assertEqual(_col(report, "x")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self):
        text = "a,b\n1,2\n3\n4,5,6\n7,8\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            report["issues"],
            [
                {"type": "ragged_row", "line": 3, "expected": 2, "actual": 1},
                {"type": "ragged_row", "line": 4, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(_col(report, "a")["distinct_count"], 2)

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self):
        text = "a,b\n\n1,2\n\n3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(
            report["issues"],
            [{"type": "ragged_row", "line": 5, "expected": 2, "actual": 1}],
        )

    def test_multiline_quoted_field_uses_physical_line_numbers(self):
        text = 'a,b\n"x\ny",1\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["issues"][0]["line"], 4)
        self.assertEqual(report["issues"][0]["type"], "ragged_row")

    def test_leading_blank_line_shifts_header_line(self):
        report = profile_csv("\na,a\n1,2\n")
        self.assertEqual(
            report["issues"],
            [{"type": "duplicate_header", "line": 2, "index": 1, "name": "a"}],
        )


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_names(self):
        report = profile_csv("id, name ,id,name\n1,a,2,b\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name"])
        self.assertEqual(
            report["issues"],
            [
                {"type": "duplicate_header", "line": 1, "index": 2, "name": "id"},
                {"type": "duplicate_header", "line": 1, "index": 3, "name": "name"},
            ],
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(
            profile_csv(""),
            {"delimiter": ",", "row_count": 0, "columns": [], "issues": []},
        )

    def test_whitespace_and_blank_lines_only(self):
        report = profile_csv("\n\n   \n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])
        self.assertEqual(report["issues"], [])

    def test_all_null_column(self):
        report = profile_csv("a,b\n,1\n,2\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertEqual(
            report["issues"],
            [{"type": "high_null", "column": "a", "index": 0, "null_rate": 1.0}],
        )


class TestTypeDrift(unittest.TestCase):
    def test_drift_in_mostly_numeric_column(self):
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(
            report["issues"],
            [
                {
                    "type": "type_drift",
                    "line": 4,
                    "index": 0,
                    "column": "v",
                    "expected": "numeric",
                    "actual": "string",
                }
            ],
        )
        self.assertEqual(_col(report, "v")["type"], "string")

    def test_no_drift_when_no_majority(self):
        report = profile_csv("v\n1\nx\ny\n")
        self.assertEqual(report["issues"], [])

    def test_int_among_floats_is_not_drift(self):
        report = profile_csv("v\n1.5\n2\n2.5\n")
        self.assertEqual(report["issues"], [])


class TestHighNull(unittest.TestCase):
    def test_threshold_is_strict(self):
        text = "a,b\n,1\n2,\n"
        report = profile_csv(text)
        self.assertEqual(report["issues"], [])
        report = profile_csv(text, high_null_threshold=0.4)
        self.assertEqual(
            [i["column"] for i in report["issues"] if i["type"] == "high_null"],
            ["a", "b"],
        )

    def test_default_threshold(self):
        self.assertEqual(DEFAULT_HIGH_NULL_THRESHOLD, 0.5)


class TestDeterminismAndOptions(unittest.TestCase):
    def test_json_serializable_and_deterministic(self):
        text = "b,a\n1,x\n,y\n2.5,z\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a"])
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_custom_delimiter(self):
        report = profile_csv("a;b\n1;2\n3\n", delimiter=";")
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["issues"][0]["line"], 3)

    def test_quoted_delimiter_stays_in_cell(self):
        report = profile_csv('a,b\n"x,y",1\n')
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(_col(report, "a")["distinct_count"], 1)

    def test_text_must_be_str(self):
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n1,2\n")
        with self.assertRaises(TypeError):
            profile_csv(None)

    def test_invalid_delimiter(self):
        for bad in ("", ";;", None, 1):
            with self.subTest(delimiter=bad):
                with self.assertRaises(ValueError):
                    profile_csv("a\n1\n", delimiter=bad)

    def test_invalid_threshold(self):
        for bad in (-0.1, 1.5, True, "0.5", None):
            with self.subTest(threshold=bad):
                with self.assertRaises(ValueError):
                    profile_csv("a\n1\n", high_null_threshold=bad)


if __name__ == "__main__":
    unittest.main()
