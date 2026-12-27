import json
import unittest

from repo_ready.csv_profiler_d27o10c_228 import profile_csv


def _col(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types_and_stats(self) -> None:
        text = "i,f,b,s\n1,1.5,true,x\n2,2,False,y\n3,,TRUE,x\n"
        report = profile_csv(text)
        self.assertEqual(report["delimiter"], ",")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["i", "f", "b", "s"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3])

        i = _col(report, "i")
        self.assertEqual((i["type"], i["min"], i["max"]), ("int", 1, 3))
        self.assertEqual((i["null_count"], i["null_rate"], i["distinct_count"]), (0, 0.0, 3))

        f = _col(report, "f")
        self.assertEqual((f["type"], f["min"], f["max"]), ("float", 1.5, 2.0))
        self.assertEqual((f["null_count"], f["null_rate"]), (1, 1 / 3))

        b = _col(report, "b")
        self.assertEqual(b["type"], "bool")
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])
        self.assertEqual(b["distinct_count"], 3)

        s = _col(report, "s")
        self.assertEqual((s["type"], s["min"], s["max"], s["distinct_count"]), ("string", "x", "y", 2))
        self.assertEqual(report["issues"], [])

    def test_int_float_join_to_float(self) -> None:
        report = profile_csv("n\n1\n2.5\n")
        self.assertEqual(_col(report, "n")["type"], "float")

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        d = _col(report, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual(report["issues"], [])

    def test_invalid_iso_dates_are_strings(self) -> None:
        report = profile_csv("d\n2023-02-30\n2024-02-29\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_non_finite_floats_are_strings(self) -> None:
        report = profile_csv("x\n1e999\n1\n")
        self.assertEqual(_col(report, "x")["type"], "string")

    def test_ragged_rows_report_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            [issue for issue in report["issues"] if issue["kind"] == "ragged_row"],
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        # A missing trailing cell counts as null.
        self.assertEqual(_col(report, "c")["null_count"], 1)

    def test_blank_lines_are_skipped_but_counted_for_line_numbers(self) -> None:
        text = "a\n\n1\n\nx\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        drift = [i for i in report["issues"] if i["kind"] == "type_drift"]
        self.assertEqual(drift[0]["line"], 5)

    def test_multiline_quoted_record_uses_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n3\n'
        report = profile_csv(text)
        ragged = [i for i in report["issues"] if i["kind"] == "ragged_row"]
        self.assertEqual(ragged, [{"kind": "ragged_row", "line": 4, "expected": 2, "actual": 1}])

    def test_type_drift_reports_row_line(self) -> None:
        text = "n,s\n1,a\n2,b\nthree,c\n4,d\n"
        report = profile_csv(text)
        self.assertEqual(
            [i for i in report["issues"] if i["kind"] == "type_drift"],
            [{"kind": "type_drift", "line": 4, "column": "n", "expected": "number", "actual": "string"}],
        )

    def test_string_dominant_columns_have_no_drift(self) -> None:
        report = profile_csv("s\nabc\ndef\n12\ntrue\n")
        self.assertEqual(report["issues"], [])
        self.assertEqual(_col(report, "s")["type"], "string")

    def test_duplicate_headers(self) -> None:
        report = profile_csv("a,b,a,c,a\n1,2,3,4,5\n")
        self.assertEqual(
            report["issues"],
            [{"kind": "duplicate_header", "line": 1, "column": "a", "indices": [0, 2, 4]}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "a", "c", "a"])

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n4,\n"
        report = profile_csv(text)
        self.assertEqual(
            [i for i in report["issues"] if i["kind"] == "high_null"],
            [{"kind": "high_null", "line": None, "column": "b", "null_rate": 0.75}],
        )

    def test_high_null_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,x\n"
        self.assertEqual(
            [i["column"] for i in profile_csv(text)["issues"] if i["kind"] == "high_null"],
            ["b"],
        )
        self.assertEqual(
            [i for i in profile_csv(text, high_null_threshold=0.6)["issues"] if i["kind"] == "high_null"],
            [],
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(profile_csv(""), {"delimiter": ",", "row_count": 0, "columns": [], "issues": []})
        self.assertEqual(profile_csv("\n\n")["columns"], [])
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)
        self.assertEqual(_col(report, "a")["type"], "string")
        self.assertEqual(report["issues"], [])

    def test_sniffs_delimiter_and_accepts_explicit(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["delimiter"], ";")
        self.assertEqual(profile_csv("a|b\n1|2\n")["delimiter"], "|")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["delimiter"], "\t")
        self.assertEqual(profile_csv("single\nvalue\n")["delimiter"], ",")
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(_col(report, "b")["type"], "int")

    def test_reports_are_json_serializable_and_deterministic(self) -> None:
        text = "z,a\n2024-01-01,1.5\n,\nx,2\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        json.dumps(first)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter=";;")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)


if __name__ == "__main__":
    unittest.main()
