import json
import unittest

from repo_ready.csv_profiler_d26o7b_127 import profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_per_column_types_nulls_distinct_and_bounds(self):
        text = (
            "id,price,active,name,when\n"
            "1,2.5,true,alice,2024-01-02\n"
            "2,,False,bob,2024-03-04\n"
            "3,4,true,,2023-12-31\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "name", "when"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

        ident = _col(report, "id")
        self.assertEqual(ident["type"], "int")
        self.assertEqual((ident["min"], ident["max"]), (1, 3))
        self.assertEqual(ident["distinct_count"], 3)
        self.assertEqual(ident["null_count"], 0)
        self.assertEqual(ident["null_rate"], 0.0)

        price = _col(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (2.5, 4.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3)

        active = _col(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertIsNone(active["min"])
        self.assertIsNone(active["max"])

        name = _col(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))

    def test_int_counts_as_float_once_column_holds_float(self):
        report = profile_csv("v\n1\n2\n3.5\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_int_column_with_float_is_not_drift_for_majority_float(self):
        report = profile_csv("v\n1.5\n2.5\n3\nx\n")
        self.assertEqual(_col(report, "v")["type"], "float")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(5, "x")])

    def test_short_column_drift_is_reported(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [{"line": 4, "column": "n", "position": 1, "value": "x",
              "found_type": "string", "expected_type": "int"}],
        )
        self.assertEqual((_col(report, "n")["min"], _col(report, "n")["max"]), (1, 3))

    def test_tie_breaks_by_fixed_type_order(self):
        report = profile_csv("n\n1\nx\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(report["anomalies"]["type_drift"][0]["line"], 3)

    def test_non_finite_and_malformed_numbers_are_strings(self):
        report = profile_csv("v\n1\n2\n3\n4\nnan\ninf\n1e999\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual([d["line"] for d in report["anomalies"]["type_drift"]], [6, 7, 8])


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_exact_lines_and_excluded(self):
        text = "a,b\n1,2\n3\n4,5,6\n7,8\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 3, "expected": 2, "found": 1},
             {"line": 4, "expected": 2, "found": 3}],
        )
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_col(report, "a")["max"], 7)

    def test_blank_lines_are_not_rows_and_do_not_shift_lines(self):
        report = profile_csv("a,b\n\n1,2\n\n3\n")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["anomalies"]["ragged_rows"],
                         [{"line": 5, "expected": 2, "found": 1}])

    def test_quoted_multiline_record_uses_start_line(self):
        text = 'a,b\n"x\ny",1\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["anomalies"]["ragged_rows"],
                         [{"line": 4, "expected": 2, "found": 1}])
        self.assertEqual(report["row_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported_and_columns_kept_separately(self):
        report = profile_csv("x, y ,x\n1,2,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [{"name": "x", "positions": [1, 3], "line": 1}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])
        self.assertEqual(_col_at(report, 3)["max"], 3)


def _col_at(report, position):
    return report["columns"][position - 1]


class TestHighNull(unittest.TestCase):
    def test_columns_above_threshold_are_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n3,4\n")
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 2 / 3}],
        )

    def test_threshold_is_configurable(self):
        text = "a,b\n1,\n2,3\n"
        self.assertEqual(profile_csv(text)["anomalies"]["high_null_columns"], [])
        flagged = profile_csv(text, high_null_threshold=0.4)["anomalies"]["high_null_columns"]
        self.assertEqual([f["column"] for f in flagged], ["b"])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        json.dumps(report)

    def test_blank_lines_only(self):
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_no_stats_or_flags(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(len(report["columns"]), 2)
        for column in report["columns"]:
            self.assertIsNone(column["type"])
            self.assertIsNone(column["null_rate"])
            self.assertIsNone(column["min"])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])


class TestIsoDates(unittest.TestCase):
    def test_iso_dates_inferred_with_bounds(self):
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        column = _col(report, "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-02-29"))

    def test_impossible_dates_are_not_iso_dates(self):
        report = profile_csv("d\n2024-01-01\n2024-02-30\n2024-01-02\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["found_type"]) for d in drift], [(3, "string")])

    def test_non_iso_date_shapes_are_strings(self):
        report = profile_csv("d\n01/02/2024\n2024-1-2\n")
        self.assertEqual(_col(report, "d")["type"], "string")


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_repeatable(self):
        text = "b,a,c\n2,x,2024-01-01\n1,y,\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual([c["name"] for c in first["columns"]], ["b", "a", "c"])

    def test_delimiter_is_sniffed_or_explicit(self):
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a|b\n1|2\n")["dialect"]["delimiter"], "|")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(_col(report, "b")["max"], 2)

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="ab")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
