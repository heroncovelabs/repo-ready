import json
import unittest

from repo_ready.csv_profiler_d25o5_003 import HIGH_NULL_RATE, profile_csv, to_json


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report):
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.25,false,2023-12-31,beta\n"
            "3,4,true,2024-05-06,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "joined")["type"], "iso_date")
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_numeric_bounds_and_distinct(self) -> None:
        report = profile_csv("n,f\n3,0.5\n-2,2.5\n3,\n")
        n = column(report, "n")
        self.assertEqual((n["min"], n["max"]), (-2, 3))
        self.assertEqual(n["distinct_count"], 2)
        f = column(report, "f")
        self.assertEqual((f["min"], f["max"]), (0.5, 2.5))

    def test_string_bounds_are_lexicographic(self) -> None:
        report = profile_csv("name\nbeta\nalpha\ngamma\n")
        name = column(report, "name")
        self.assertEqual((name["min"], name["max"]), ("alpha", "gamma"))
        self.assertEqual(name["distinct_count"], 3)

    def test_iso_date_bounds(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-01-01\n2024-01-15\n")
        d = column(report, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2023-01-01", "2024-02-29"))

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_bool_has_no_bounds(self) -> None:
        report = profile_csv("flag\ntrue\nFALSE\n")
        flag = column(report, "flag")
        self.assertEqual(flag["type"], "bool")
        self.assertIsNone(flag["min"])
        self.assertIsNone(flag["max"])

    def test_underscore_numbers_are_strings(self) -> None:
        self.assertEqual(column(profile_csv("v\n1_000\n2_000\n"), "v")["type"], "string")


class TestNulls(unittest.TestCase):
    def test_null_count_and_rate(self) -> None:
        report = profile_csv("a,b\n1,x\n,y\n3,\n4,z\n")
        a = column(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(column(report, "b")["null_count"], 1)

    def test_short_row_counts_missing_cells_as_null(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(column(report, "b")["null_count"], 1)
        # b has 1 null in 2 rows (rate 0.5, at the threshold), so it is flagged too.
        self.assertEqual(kinds(report), [("high_null_column", 1), ("ragged_row", 3)])

    def test_high_null_column_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n4,\n")
        self.assertEqual(HIGH_NULL_RATE, 0.5)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)
        self.assertEqual(kinds(report), [("high_null_column", 1)])

    def test_null_rate_at_threshold_is_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n")
        self.assertEqual(column(report, "b")["null_rate"], 0.5)
        self.assertIn(("high_null_column", 1), kinds(report))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "expected 3 cells, got 2")

    def test_duplicate_headers_reported(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        self.assertIn("'id'", report["anomalies"][0]["detail"])

    def test_type_drift_reports_exact_line(self) -> None:
        text = "n\n1\n2\nthree\n4\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual(column(report, "n")["max"], 4)

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        text = "n\n1\n\n2\nx\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(kinds(report), [("type_drift", 5)])

    def test_quoted_newline_keeps_record_line(self) -> None:
        text = 'a,b\n"multi\nline",1\nbad\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        # b is null in 1 of 2 rows (rate 0.5), so it is flagged as well.
        self.assertEqual(kinds(report), [("high_null_column", 1), ("ragged_row", 4)])

    def test_anomalies_sorted_by_line(self) -> None:
        text = "a,a\n1,2\n3,4,5\n6\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("duplicate_header", 1), ("ragged_row", 3), ("ragged_row", 4)])


class TestEmptyAndEdgeInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        c = column(report, "a")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["null_rate"], 0.0)
        self.assertIsNone(c["min"])

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_semicolon_dialect_detected(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["max"], 4)


class TestDeterminismAndJson(unittest.TestCase):
    def test_columns_in_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_json_round_trip_and_stable(self) -> None:
        text = "a,b\n1,x\n2,\n"
        first = to_json(profile_csv(text))
        self.assertEqual(first, to_json(profile_csv(text)))
        self.assertEqual(json.loads(first)["columns"][0]["max"], 2)


if __name__ == "__main__":
    unittest.main()
