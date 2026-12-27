import csv
import json
import unittest

from repo_ready.csv_profiler_d27o9a_190 import infer_cell_type, profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def _kinds(report):
    return [i["kind"] for i in report["issues"]]


class TestInferCellType(unittest.TestCase):
    def test_types(self):
        self.assertEqual(infer_cell_type("42"), "int")
        self.assertEqual(infer_cell_type("-7"), "int")
        self.assertEqual(infer_cell_type("3.5"), "float")
        self.assertEqual(infer_cell_type("1e5"), "float")
        self.assertEqual(infer_cell_type("True"), "bool")
        self.assertEqual(infer_cell_type("false"), "bool")
        self.assertEqual(infer_cell_type("2026-01-31"), "iso_date")
        self.assertEqual(infer_cell_type("2026-02-30"), "string")
        self.assertEqual(infer_cell_type("hello"), "string")
        self.assertEqual(infer_cell_type("nan"), "string")

    def test_blank_is_null(self):
        self.assertIsNone(infer_cell_type(""))
        self.assertIsNone(infer_cell_type("   "))


class TestProfileMixedTypes(unittest.TestCase):
    def setUp(self):
        self.text = (
            "id,price,active,created,label\n"
            "1,1.5,true,2026-01-01,alpha\n"
            "2,2,false,2026-03-10,beta\n"
            "3,,true,2025-12-31,\n"
            "4,-0.5,TRUE,2026-01-01,alpha\n"
        )
        self.report = profile_csv(self.text)

    def test_column_order_and_row_count(self):
        self.assertEqual(self.report["header"], ["id", "price", "active", "created", "label"])
        self.assertEqual([c["index"] for c in self.report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(self.report["row_count"], 4)

    def test_types(self):
        self.assertEqual(_col(self.report, "id")["type"], "int")
        self.assertEqual(_col(self.report, "price")["type"], "float")
        self.assertEqual(_col(self.report, "active")["type"], "bool")
        self.assertEqual(_col(self.report, "created")["type"], "iso_date")
        self.assertEqual(_col(self.report, "label")["type"], "string")

    def test_null_rates_and_distinct(self):
        price = _col(self.report, "price")
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.25)
        self.assertEqual(price["distinct_count"], 3)
        self.assertEqual(_col(self.report, "label")["null_count"], 1)

    def test_bounds(self):
        self.assertEqual(_col(self.report, "id")["min"], 1)
        self.assertEqual(_col(self.report, "id")["max"], 4)
        self.assertEqual(_col(self.report, "price")["min"], -0.5)
        self.assertEqual(_col(self.report, "price")["max"], 2.0)
        self.assertEqual(_col(self.report, "created")["min"], "2025-12-31")
        self.assertEqual(_col(self.report, "created")["max"], "2026-03-10")
        self.assertIsNone(_col(self.report, "active")["min"])
        self.assertIsNone(_col(self.report, "active")["max"])

    def test_no_issues_for_clean_data(self):
        self.assertEqual(self.report["issues"], [])

    def test_json_serializable_and_deterministic(self):
        first = json.dumps(profile_csv(self.text), sort_keys=True)
        second = json.dumps(profile_csv(self.text), sort_keys=True)
        self.assertEqual(first, second)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self):
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cells_count_as_nulls(self):
        report = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)
        self.assertEqual(_col(report, "b")["type"], "string")

    def test_quoted_multiline_field_keeps_record_line(self):
        text = 'a,b\n1,"x\ny"\n2\n'
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual(ragged[0]["line"], 4)

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self):
        text = "a,b\n\n1,2,3\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["issues"][0]["line"], 3)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["issues"],
            [{"kind": "duplicate_header", "line": 1, "column": "id", "columns": [1, 3]}],
        )
        self.assertEqual(report["header"], ["id", "name", "id"])
        self.assertEqual(len(report["columns"]), 3)


class TestTypeDrift(unittest.TestCase):
    def test_drift_rows_with_lines(self):
        text = "n,flag\n1,true\n2,false\nx,true\n3,\n4,maybe\n"
        report = profile_csv(text)
        drift = [i for i in report["issues"] if i["kind"] == "type_drift"]
        self.assertEqual(
            [(i["line"], i["column"], i["value"]) for i in drift],
            [(4, "n", "x"), (6, "flag", "maybe")],
        )
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(_col(report, "n")["max"], 4)

    def test_string_column_has_no_drift(self):
        report = profile_csv("v\na\n1\nb\n")
        self.assertEqual(_kinds(report), [])


class TestHighNull(unittest.TestCase):
    def test_default_threshold(self):
        report = profile_csv("a,b\n,1\n,2\n3,\n,\n")
        high = [i for i in report["issues"] if i["kind"] == "high_null"]
        self.assertEqual([i["column"] for i in high], ["a"])
        self.assertEqual(high[0]["null_rate"], 0.75)
        # exactly 0.5 is not strictly above the default threshold
        self.assertEqual(_col(report, "b")["null_rate"], 0.5)

    def test_custom_threshold(self):
        report = profile_csv("a,b\n,1\n2,\n", high_null_threshold=0.4)
        self.assertEqual(_kinds(report), ["high_null", "high_null"])
        report = profile_csv("a,b\n,1\n2,\n", high_null_threshold=0.5)
        self.assertEqual(_kinds(report), [])

    def test_threshold_zero_flags_any_null(self):
        report = profile_csv("a,b\n1,\n", high_null_threshold=0)
        self.assertEqual([i["column"] for i in report["issues"]], ["b"])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_string(self):
        report = profile_csv("")
        self.assertEqual(
            report,
            {
                "dialect": {"delimiter": ",", "quotechar": '"'},
                "header": [],
                "row_count": 0,
                "columns": [],
                "issues": [],
            },
        )

    def test_only_blank_lines(self):
        self.assertEqual(profile_csv("\n\n\n")["columns"], [])

    def test_header_only(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 0.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_all_null_column(self):
        report = profile_csv("a,b\n,1\n,2\n")
        col = _col(report, "a")
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_rate"], 1.0)


class TestDialect(unittest.TestCase):
    def test_semicolon_detected(self):
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_col(report, "c")["type"], "int")

    def test_tab_and_pipe_detected(self):
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a|b|c\n1|2|3\n")["dialect"]["delimiter"], "|")

    def test_explicit_delimiter(self):
        report = profile_csv("a|b\n1,5|2\n", delimiter="|")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(_col(report, "a")["type"], "string")

    def test_bom_is_stripped(self):
        report = profile_csv("\ufeffid,x\n1,2\n")
        self.assertEqual(report["header"], ["id", "x"])


class TestErrors(unittest.TestCase):
    def test_non_string_text(self):
        with self.assertRaises(TypeError):
            profile_csv(None)
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")

    def test_bad_delimiter(self):
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=",;")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=1)

    def test_bad_threshold(self):
        for bad in (-0.1, 1.5, True, "0.5", float("nan")):
            with self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)

    def test_malformed_csv(self):
        # a field above the csv module's field size limit raises csv.Error
        with self.assertRaises(ValueError):
            profile_csv("a\n" + "x" * (csv.field_size_limit() + 1) + "\n")


if __name__ == "__main__":
    unittest.main()
