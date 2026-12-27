import json
import unittest

from repo_ready.csv_profiler_d27o9a_015 import profile_csv


def _kinds(report):
    return [(issue["kind"], issue["line"]) for issue in report["issues"]]


class TestMixedTypes(unittest.TestCase):
    TEXT = (
        "id,price,active,joined,name\n"
        "1,1.5,true,2024-01-01,ann\n"
        "2,2,false,2024-03-01,\n"
        "3,,TRUE,2024-02-01,cy\n"
    )

    def setUp(self):
        self.report = profile_csv(self.TEXT)
        self.columns = {col["name"]: col for col in self.report["columns"]}

    def test_row_count_and_column_order(self):
        self.assertEqual(self.report["row_count"], 3)
        self.assertEqual([c["name"] for c in self.report["columns"]],
                         ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in self.report["columns"]], [0, 1, 2, 3, 4])

    def test_int_column(self):
        col = self.columns["id"]
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))
        self.assertEqual(col["distinct_count"], 3)
        self.assertEqual(col["null_count"], 0)
        self.assertEqual(col["null_rate"], 0.0)

    def test_float_column_widens_int_and_counts_nulls(self):
        col = self.columns["price"]
        self.assertEqual(col["type"], "float")
        self.assertEqual((col["min"], col["max"]), (1.5, 2.0))
        self.assertIsInstance(col["min"], float)
        self.assertIsInstance(col["max"], float)
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["null_rate"], 0.3333)

    def test_bool_column(self):
        col = self.columns["active"]
        self.assertEqual(col["type"], "bool")
        self.assertEqual((col["min"], col["max"]), (False, True))

    def test_iso_date_column(self):
        col = self.columns["joined"]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2024-01-01", "2024-03-01"))
        self.assertEqual(col["distinct_count"], 3)

    def test_string_column_with_null(self):
        col = self.columns["name"]
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual((col["min"], col["max"]), ("ann", "cy"))
        self.assertEqual(self.report["issues"], [])

    def test_report_is_json_serializable_and_deterministic(self):
        first = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        second = json.dumps(profile_csv(self.TEXT), sort_keys=True)
        self.assertEqual(first, second)


class TestTypeInference(unittest.TestCase):
    def test_invalid_calendar_date_is_string(self):
        report = profile_csv("d\n2024-01-05\n2024-02-30\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_iso_date_pattern_must_be_exact(self):
        report = profile_csv("d\n2024-1-05\n2024-01-06\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_non_finite_float_is_string(self):
        report = profile_csv("x\n1e999\n2\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_signed_and_decimal_numbers(self):
        report = profile_csv("a,b,c\n+5,-.5,1.\n-3,2e3,4\n")
        types = [c["type"] for c in report["columns"]]
        self.assertEqual(types, ["int", "float", "float"])
        self.assertEqual(report["columns"][0]["min"], -3)
        self.assertEqual(report["columns"][1]["max"], 2000.0)

    def test_whitespace_is_stripped_and_blank_is_null(self):
        report = profile_csv("a\n  7 \n   \n")
        col = report["columns"][0]
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["max"], 7)

    def test_tie_between_types_is_string(self):
        report = profile_csv("a\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["issues"], [])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self):
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(_kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["issues"][0]["message"], "expected 2 fields, found 1")
        self.assertEqual(report["issues"][1]["message"], "expected 2 fields, found 3")

    def test_missing_cells_count_as_null(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(report["columns"][1]["null_count"], 1)
        self.assertEqual(report["columns"][1]["null_rate"], 0.5)
        self.assertEqual(report["row_count"], 2)

    def test_line_numbers_with_quoted_newline(self):
        report = profile_csv('a,b\n"x\ny",1,9\n3,4\n')
        self.assertEqual(_kinds(report), [("ragged_row", 2)])
        self.assertEqual(report["row_count"], 2)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_header_line(self):
        report = profile_csv("a,a,b,a\n1,2,3,4\n")
        self.assertEqual(
            [(i["kind"], i["line"], i["column"]) for i in report["issues"]],
            [("duplicate_header", 1, "a"), ("duplicate_header", 1, "a")],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "a", "b", "a"])

    def test_header_line_after_blank_line(self):
        report = profile_csv("\n\nx,x\n1,2\n")
        self.assertEqual(_kinds(report), [("duplicate_header", 3)])


class TestTypeDrift(unittest.TestCase):
    def test_drift_reported_with_exact_line(self):
        report = profile_csv("n\n1\n2\nthree\n4\n")
        col = report["columns"][0]
        self.assertEqual(col["type"], "int")
        self.assertEqual(_kinds(report), [("type_drift", 4)])
        self.assertEqual(report["issues"][0]["column"], "n")
        self.assertEqual((col["min"], col["max"]), (1, 4))

    def test_int_in_float_column_is_not_drift(self):
        report = profile_csv("v\n1.5\n2\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["issues"], [])

    def test_string_column_has_no_drift(self):
        report = profile_csv("v\nabc\n12\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["issues"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_reported(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(
            [(i["kind"], i["line"], i["column"]) for i in report["issues"]],
            [("high_null", None, "b")],
        )

    def test_threshold_is_configurable(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.7)
        self.assertEqual(report["issues"], [])

    def test_threshold_is_strict(self):
        report = profile_csv("a\n\nx\n", high_null_threshold=0.5)
        self.assertEqual(report["issues"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(
            profile_csv(""),
            {"delimiter": ",", "row_count": 0, "columns": [], "issues": []},
        )

    def test_only_blank_lines(self):
        report = profile_csv("\n\r\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        for col in report["columns"]:
            self.assertEqual(col["null_rate"], 0.0)
            self.assertEqual(col["distinct_count"], 0)
            self.assertIsNone(col["min"])
            self.assertIsNone(col["max"])

    def test_blank_lines_are_skipped(self):
        report = profile_csv("a\n\n1\n\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["columns"][0]["max"], 1)

    def test_all_null_column_is_string(self):
        report = profile_csv("a,b\n1,\n2,\n")
        col = report["columns"][1]
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)
        self.assertIsNone(col["min"])


class TestDelimiterAndErrors(unittest.TestCase):
    def test_custom_delimiter(self):
        report = profile_csv("a;b\n1;x\n", delimiter=";")
        self.assertEqual(report["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_non_string_text_raises(self):
        with self.assertRaises(TypeError):
            profile_csv(None)
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")

    def test_bad_delimiter_raises(self):
        for bad in ("", ";;", None, 1):
            with self.subTest(delimiter=bad):
                with self.assertRaises(ValueError):
                    profile_csv("a\n1\n", delimiter=bad)

    def test_threshold_out_of_range_raises(self):
        for bad in (-0.1, 1.1):
            with self.subTest(threshold=bad):
                with self.assertRaises(ValueError):
                    profile_csv("a\n1\n", high_null_threshold=bad)

    def test_oversized_field_raises_value_error(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * 200000 + "\n")


if __name__ == "__main__":
    unittest.main()
