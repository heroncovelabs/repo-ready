import json
import unittest

from repo_ready.csv_profiler_d27o9b_027 import infer_cell_type, profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestInferCellType(unittest.TestCase):
    def test_each_type(self):
        self.assertEqual(infer_cell_type("true"), "bool")
        self.assertEqual(infer_cell_type("FALSE"), "bool")
        self.assertEqual(infer_cell_type("-12"), "int")
        self.assertEqual(infer_cell_type("1.5"), "float")
        self.assertEqual(infer_cell_type("1e3"), "float")
        self.assertEqual(infer_cell_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_cell_type("hello"), "string")
        self.assertIsNone(infer_cell_type("   "))

    def test_nan_and_inf_are_strings(self):
        self.assertEqual(infer_cell_type("nan"), "string")
        self.assertEqual(infer_cell_type("inf"), "string")

    def test_invalid_calendar_date_is_string(self):
        self.assertEqual(infer_cell_type("2023-02-30"), "string")
        self.assertEqual(infer_cell_type("2023-13-01"), "string")


class TestMixedTypes(unittest.TestCase):
    def test_column_types_null_rates_and_bounds(self):
        text = "a,b,c,d,e\n1,1.5,true,2020-01-01,x\n2,,false,2021-06-15,y\n,3,true,,x\n"
        r = profile_csv(text)
        self.assertEqual(r["row_count"], 3)
        self.assertEqual(r["well_formed_row_count"], 3)
        a = _col(r, "a")
        self.assertEqual(a["type"], "int")
        self.assertEqual(a["null_count"], 1)
        self.assertAlmostEqual(a["null_rate"], 1 / 3)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((a["min"], a["max"]), (1, 2))
        b = _col(r, "b")
        self.assertEqual(b["type"], "float")
        self.assertEqual((b["min"], b["max"]), (1.5, 3.0))
        self.assertEqual(_col(r, "c")["type"], "bool")
        self.assertIsNone(_col(r, "c")["min"])
        self.assertEqual(_col(r, "e")["type"], "string")
        self.assertEqual((_col(r, "e")["min"], _col(r, "e")["max"]), ("x", "y"))
        self.assertEqual(r["type_drift"], [])

    def test_drift_in_short_column_reported_with_line(self):
        r = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(r, "n")["type"], "int")
        self.assertEqual(len(r["type_drift"]), 1)
        d = r["type_drift"][0]
        self.assertEqual(d["line"], 4)
        self.assertEqual(d["value"], "x")
        self.assertEqual(d["expected_type"], "int")
        self.assertEqual(d["actual_type"], "string")

    def test_int_counts_as_float_once_float_present(self):
        r = profile_csv("v\n1.5\n2\n3\n")
        self.assertEqual(_col(r, "v")["type"], "float")
        self.assertEqual(r["type_drift"], [])

    def test_dominant_type_decides_and_minority_drifts(self):
        r = profile_csv("v\n2024-01-01\n2024-01-02\nabc\n2024-01-03\n")
        self.assertEqual(_col(r, "v")["type"], "iso_date")
        self.assertEqual([d["line"] for d in r["type_drift"]], [4])

    def test_every_non_dominant_cell_is_drift(self):
        r = profile_csv("v\n1\nfoo\nbar\n2\n")
        self.assertEqual([d["line"] for d in r["type_drift"]], [3, 4])

    def test_tie_prefers_earlier_type_in_order(self):
        r = profile_csv("v\n1\nx\n")
        self.assertEqual(_col(r, "v")["type"], "int")
        self.assertEqual([d["line"] for d in r["type_drift"]], [3])

    def test_int_column_with_float_cell_is_not_drift_when_float_dominates(self):
        r = profile_csv("v\n1\n2\n3.0\n")
        self.assertEqual(_col(r, "v")["type"], "float")
        self.assertEqual(r["type_drift"], [])
        self.assertEqual(_col(r, "v")["max"], 3.0)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_exact_lines_and_excluded(self):
        text = "a,b\n1,2\n3\n4,5,6\n7,8\n"
        r = profile_csv(text)
        self.assertEqual(
            r["ragged_rows"],
            [
                {"line": 3, "expected": 2, "actual": 1},
                {"line": 4, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(r["row_count"], 4)
        self.assertEqual(r["well_formed_row_count"], 2)
        self.assertEqual(_col(r, "a")["max"], 7)

    def test_multiline_quoted_record_uses_start_line(self):
        text = 'a,b\n"x\ny",1\n5\n'
        r = profile_csv(text)
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])

    def test_blank_lines_are_skipped_and_counted_by_real_line(self):
        text = "a,b\n\n1,2\n3\n"
        r = profile_csv(text)
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(r["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported_with_indices(self):
        r = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        self.assertEqual(
            r["duplicate_headers"],
            [
                {"name": "id", "indices": [0, 2]},
                {"name": "name", "indices": [1, 3]},
            ],
        )
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "name", "id", "name", "x"])

    def test_unique_headers_report_nothing(self):
        r = profile_csv("a,b\n1,2\n")
        self.assertEqual(r["duplicate_headers"], [])


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_columns_use_threshold(self):
        text = "a,b\n1,\n2,\n3,4\n"
        r = profile_csv(text)
        self.assertEqual(
            r["high_null_columns"],
            [{"index": 1, "name": "b", "null_rate": 2 / 3}],
        )
        r2 = profile_csv(text, high_null_threshold=0.7)
        self.assertEqual(r2["high_null_columns"], [])

    def test_all_null_column_is_high_null_and_untyped(self):
        r = profile_csv("a,b\n1,\n2,\n")
        b = _col(r, "b")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(b["distinct_count"], 0)
        self.assertIsNone(b["min"])
        self.assertEqual(r["high_null_columns"][0]["name"], "b")

    def test_column_null_rate_at_threshold_is_not_high(self):
        r = profile_csv("a,b\n1,\n2,4\n")
        self.assertEqual(r["high_null_columns"], [])


class TestISODates(unittest.TestCase):
    def test_iso_date_bounds_are_chronological(self):
        r = profile_csv("d\n2021-12-31\n2020-02-29\n2022-01-01\n")
        d = _col(r, "d")
        self.assertEqual(d["type"], "iso_date")
        self.assertEqual((d["min"], d["max"]), ("2020-02-29", "2022-01-01"))
        self.assertEqual(d["distinct_count"], 3)

    def test_invalid_dates_drift_out_of_iso_date_column(self):
        r = profile_csv("d\n2020-01-01\n2020-02-30\n2020-03-01\n")
        self.assertEqual(_col(r, "d")["type"], "iso_date")
        self.assertEqual(r["type_drift"][0]["line"], 3)
        self.assertEqual(r["type_drift"][0]["actual_type"], "string")

    def test_datetime_with_time_is_not_iso_date(self):
        self.assertEqual(infer_cell_type("2020-01-01T10:00:00"), "string")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["ragged_rows"], [])
        self.assertEqual(r["type_drift"], [])

    def test_whitespace_only_text(self):
        r = profile_csv("\n\n  \n")
        self.assertEqual(r["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual([c["name"] for c in r["columns"]], ["a", "b"])
        self.assertEqual(_col(r, "a")["null_rate"], 0.0)
        self.assertEqual(_col(r, "a")["type"], "string")


class TestDialectAndDeterminism(unittest.TestCase):
    def test_semicolon_dialect_sniffed(self):
        text = "a;b;c\n1;2;3\n4;5;6\n7;8;9\n"
        r = profile_csv(text)
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(len(r["columns"]), 3)

    def test_report_is_json_serializable_and_stable(self):
        text = "a,b,c\n1,x,2020-01-01\n2,,2020-01-02\n3,y\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual([c["index"] for c in first["columns"]], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
