import csv
import json
import unittest

from repo_ready.csv_profiler_d25o6b_151 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestCsvProfiler(unittest.TestCase):
    def test_mixed_types_and_stats(self) -> None:
        text = "id,price,active,name,seen\n1,1.5,true,ann,2024-01-02\n2,2,False,bob,2024-03-04\n3,,true,ann,\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "name", "seen"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

        idc = _col(report, "id")
        self.assertEqual(idc["type"], "int")
        self.assertEqual((idc["min"], idc["max"]), (1, 3))
        self.assertEqual(idc["distinct_count"], 3)
        self.assertEqual(idc["null_count"], 0)

        price = _col(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], round(1 / 3, 6))

        active = _col(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))

        name = _col(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))

        seen = _col(report, "seen")
        self.assertEqual(seen["type"], "iso_date")
        self.assertEqual((seen["min"], seen["max"]), ("2024-01-02", "2024-03-04"))
        self.assertEqual(seen["null_count"], 1)

        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["ragged_rows"], [])
        self.assertEqual(report["duplicate_headers"], [])
        self.assertEqual(report["high_null_columns"], [])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_ragged_rows_report_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        # short row counts missing cell as null
        self.assertEqual(_col(report, "c")["null_count"], 1)

    def test_blank_lines_skipped_and_quoted_newline_line_numbers(self) -> None:
        text = '\nname,val\n\n"multi\nline",1\nx\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["ragged_rows"], [{"line": 6, "expected": 2, "actual": 1}])
        self.assertEqual(_col(report, "name")["distinct_count"], 2)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,other\n1,a,2,b,3\n")
        self.assertEqual(
            report["duplicate_headers"],
            [
                {"name": "id", "line": 1, "columns": [1, 3]},
                {"name": "name", "line": 1, "columns": [2, 4]},
            ],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b,c\n,1,\n,2,x\n,3,\n"
        report = profile_csv(text)
        self.assertEqual(
            report["high_null_columns"],
            [
                {"index": 1, "name": "a", "null_rate": 1.0},
                {"index": 3, "name": "c", "null_rate": 0.666667},
            ],
        )
        strict = profile_csv(text, high_null_threshold=1.0)
        self.assertEqual(strict["high_null_columns"], [])
        loose = profile_csv(text, high_null_threshold=0)
        self.assertEqual([c["name"] for c in loose["high_null_columns"]], ["a", "c"])

    def test_type_drift_with_exact_lines(self) -> None:
        text = "n\n1\n2\nthree\n4\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "n")["type"], "string")
        self.assertEqual(
            report["type_drift"],
            [
                {
                    "column": "n",
                    "column_index": 1,
                    "line": 4,
                    "expected": "int",
                    "actual": "string",
                    "value": "three",
                }
            ],
        )

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("v\n1\n2.5\n-3\n")
        v = _col(report, "v")
        self.assertEqual(v["type"], "float")
        self.assertEqual((v["min"], v["max"]), (-3.0, 2.5))
        self.assertEqual(report["type_drift"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        d = _col(report, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-02-29"))

    def test_invalid_iso_dates_are_strings(self) -> None:
        report = profile_csv("d\n2023-02-30\n2024-01-01\n")
        self.assertEqual(_col(report, "d")["type"], "string")

    def test_non_finite_floats_are_strings(self) -> None:
        report = profile_csv("x\n1e400\n2\n")
        self.assertEqual(_col(report, "x")["type"], "string")

    def test_empty_input(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["ragged_rows"], [])
        json.dumps(report)

    def test_blank_only_input(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        a = _col(report, "a")
        self.assertEqual(a["type"], "string")
        self.assertEqual(a["null_rate"], 0.0)
        self.assertIsNone(a["min"])
        self.assertIsNone(a["max"])
        self.assertEqual(report["high_null_columns"], [])

    def test_empty_cells_only_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = _col(report, "b")
        self.assertEqual(b["type"], "string")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertIsNone(b["min"])
        self.assertEqual(b["distinct_count"], 0)

    def test_explicit_delimiter_and_sniffing(self) -> None:
        semi = profile_csv("a;b\n1;2\n")
        self.assertEqual(semi["delimiter"], ";")
        self.assertEqual(_col(semi, "b")["type"], "int")
        tab = profile_csv("a\tb\n1\t2\n")
        self.assertEqual(tab["delimiter"], "\t")
        forced = profile_csv("a,b\n1,2\n", delimiter=",")
        self.assertEqual(forced["delimiter"], ",")
        self.assertEqual(profile_csv("solo\nx\n")["delimiter"], ",")

    def test_error_paths(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", high_null_threshold=-0.1)
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", high_null_threshold=True)  # type: ignore[arg-type]

    def test_malformed_csv_raises_value_error(self) -> None:
        big = "a\n" + "x" * (csv.field_size_limit() + 1) + "\n"
        with self.assertRaises(ValueError) as ctx:
            profile_csv(big, delimiter=",")
        self.assertIn("line 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
