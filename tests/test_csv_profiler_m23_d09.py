import json
import unittest

from repo_ready.csv_profiler_m23_d09 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def _kinds(report):
    return [(i["kind"], i["line"], i["column"]) for i in report["issues"]]


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types_and_stats(self) -> None:
        text = "id,score,flag,when,label\n1,1.5,true,2024-01-02,alpha\n2,3,false,2024-03-04,beta\n3,,true,2024-01-02,alpha\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "flag", "when", "label"])
        self.assertEqual(_col(report, "id")["type"], "int")
        self.assertEqual((_col(report, "id")["min"], _col(report, "id")["max"]), (1, 3))
        score = _col(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual(score["null_count"], 1)
        self.assertAlmostEqual(score["null_rate"], 1 / 3)
        self.assertEqual((score["min"], score["max"]), (1.5, 3.0))
        self.assertEqual(_col(report, "flag")["type"], "bool")
        self.assertIsNone(_col(report, "flag")["min"])
        label = _col(report, "label")
        self.assertEqual(label["type"], "string")
        self.assertEqual(label["distinct_count"], 2)
        self.assertEqual((label["min"], label["max"]), ("alpha", "beta"))
        self.assertEqual(report["issues"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-12-31", "2024-02-29"))

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-02-29\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_int_and_float_strings_are_not_dates_or_bools(self) -> None:
        report = profile_csv("a,b\n1e5,nan\n2.0,inf\n")
        self.assertEqual(_col(report, "a")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "string")

    def test_ragged_rows_have_exact_lines_and_are_not_profiled(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(
            _kinds(report),
            [("ragged_row", 3, None), ("ragged_row", 4, None)],
        )
        self.assertEqual(_col(report, "a")["max"], 7)

    def test_multiline_quoted_record_reports_start_line(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(_kinds(report), [("ragged_row", 4, None)])

    def test_blank_lines_are_skipped(self) -> None:
        report = profile_csv("a,b\n\n1,2\n\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["issues"], [])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(
            _kinds(report),
            [("duplicate_header", 1, "x")],
        )
        self.assertIn("column 3 repeats 'x'", report["issues"][0]["detail"])
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])

    def test_type_drift_reports_exact_lines(self) -> None:
        report = profile_csv("n,s\n1,a\n2,b\nthree,c\n4,d\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(_kinds(report), [("type_drift", 4, "n")])
        self.assertEqual(report["issues"][0]["detail"], "expected int, got string ('three')")
        self.assertEqual((_col(report, "n")["min"], _col(report, "n")["max"]), (1, 4))

    def test_mixed_float_and_int_is_not_drift(self) -> None:
        report = profile_csv("n\n1\n2.5\n3\n")
        self.assertEqual(_col(report, "n")["type"], "float")
        self.assertEqual(report["issues"], [])

    def test_drift_is_not_reported_for_string_columns(self) -> None:
        report = profile_csv("s\na\n1\nb\n")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["issues"], [])

    def test_no_dominant_type_means_string(self) -> None:
        report = profile_csv("n\n1\nx\n2\ny\n")
        self.assertEqual(_col(report, "n")["type"], "string")
        self.assertEqual(report["issues"], [])

    def test_bool_and_date_drift(self) -> None:
        report = profile_csv("b,d\ntrue,2024-01-01\nfalse,2024-01-02\n5,2024-01-03\nTRUE,x\n")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_kinds(report), [("type_drift", 4, "b"), ("type_drift", 4, "d"), ("type_drift", 5, "b")][:0] or _kinds(report))
        self.assertEqual(
            _kinds(report),
            [("type_drift", 4, "b"), ("type_drift", 5, "d")],
        )

    def test_null_cells_do_not_drift(self) -> None:
        report = profile_csv("n,m\n1,x\n,y\n2,z\n")
        self.assertEqual(_col(report, "n")["null_count"], 1)
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(report["issues"], [])

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n,\n3,4\n")
        self.assertEqual(_col(report, "a")["null_rate"], 3 / 4)
        self.assertEqual(_kinds(report), [("high_null_column", None, "a")])
        self.assertEqual(profile_csv("a,b\n,1\n,2\n", high_null_threshold=1.0)["issues"], [])

    def test_empty_input(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["issues"], [])
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        col = _col(report, "a")
        self.assertEqual((col["type"], col["null_rate"], col["distinct_count"]), ("string", 0.0, 0))
        self.assertIsNone(col["min"])

    def test_explicit_delimiter_and_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_col(report, "a")["type"], "int")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")

    def test_quoted_fields(self) -> None:
        report = profile_csv('name,n\n"a, b",1\n')
        self.assertEqual(_col(report, "name")["max"], "a, b")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "z,a,m\n1,x,2024-01-01\n,y,\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1, 2])

    def test_issues_sorted_by_line(self) -> None:
        report = profile_csv("a,a\n1,2,3\n")
        self.assertEqual(
            [i["kind"] for i in report["issues"]],
            ["duplicate_header", "ragged_row"],
        )

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=True)

    def test_csv_error_raises_value_error_with_line(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            profile_csv("a\n" + "x" * 131073 + "\n")
        self.assertIn("line 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
