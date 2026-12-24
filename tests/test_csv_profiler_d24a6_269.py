import json
import unittest

from repo_ready.csv_profiler_d24a6_269 import profile_csv


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


def _kinds(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_int_column(self):
        r = profile_csv("n\n1\n-2\n+3\n")
        self.assertEqual(_col(r, "n")["type"], "int")
        self.assertEqual((_col(r, "n")["min"], _col(r, "n")["max"]), (-2, 3))

    def test_float_column_from_int_and_float_mix(self):
        r = profile_csv("x\n1\n2.5\n1e3\n")
        c = _col(r, "x")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.0, 1000.0))

    def test_bool_column_has_no_bounds(self):
        r = profile_csv("b\nTrue\nfalse\n")
        c = _col(r, "b")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_digits_are_int_not_bool(self):
        self.assertEqual(_col(profile_csv("v\n1\n0\n"), "v")["type"], "int")

    def test_mixed_types_fall_back_to_string(self):
        r = profile_csv("m\n1\nabc\n2\n")
        c = _col(r, "m")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["dominant_type"], "int")
        self.assertEqual((c["min"], c["max"]), ("1", "abc"))

    def test_nan_and_inf_are_strings(self):
        self.assertEqual(_col(profile_csv("f\nnan\n"), "f")["type"], "string")
        self.assertEqual(_col(profile_csv("f\n1e999\n"), "f")["type"], "string")

    def test_null_rate_and_distinct_count(self):
        r = profile_csv("a,b\n1,x\n,x\n  ,y\n2,\n")
        a = _col(r, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        b = _col(r, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["distinct_count"], 2)

    def test_quoted_fields_and_semicolon_dialect(self):
        r = profile_csv('name;score\n"a;b";1\n"c";2\n')
        self.assertEqual(r["dialect"]["delimiter"], ";")
        self.assertEqual(r["header"], ["name", "score"])
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(_col(r, "name")["distinct_count"], 2)


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column_with_bounds(self):
        r = profile_csv("d\n2024-01-05\n2023-12-31\n")
        c = _col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-01-05"))

    def test_invalid_calendar_date_is_string(self):
        self.assertEqual(_col(profile_csv("d\n2024-02-30\n"), "d")["type"], "string")

    def test_date_format_other_than_iso_is_string(self):
        self.assertEqual(_col(profile_csv("d\n01/02/2024\n"), "d")["type"], "string")

    def test_mixed_date_and_int_is_string(self):
        self.assertEqual(_col(profile_csv("d\n2024-01-01\n5\n"), "d")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_line_numbers(self):
        r = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = _kinds(r, "ragged_row")
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_missing_cells_count_as_null(self):
        r = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(r, "b")["null_count"], 1)

    def test_line_number_accounts_for_quoted_newline(self):
        r = profile_csv('a,b\n"multi\nline",1\n2\n')
        ragged = _kinds(r, "ragged_row")
        self.assertEqual(len(ragged), 1)
        self.assertEqual(ragged[0]["line"], 4)

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self):
        r = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(r["row_count"], 2)
        self.assertEqual(_kinds(r, "ragged_row")[0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_with_positions(self):
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            _kinds(r, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 1, "name": "id", "positions": [1, 3]}],
        )

    def test_duplicate_headers_keep_one_profile_per_position(self):
        r = profile_csv("id,id\n1,2\n")
        self.assertEqual([c["index"] for c in r["columns"]], [1, 2])
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "id"])

    def test_header_on_later_line_reports_that_line(self):
        r = profile_csv("\n\nx,x\n1,2\n")
        self.assertEqual(_kinds(r, "duplicate_header")[0]["line"], 3)


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_column_flagged(self):
        r = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.5)
        self.assertEqual(
            _kinds(r, "high_null"),
            [{"kind": "high_null", "line": 1, "column": "b", "index": 2, "null_rate": 0.666667}],
        )

    def test_high_null_threshold_is_exclusive(self):
        r = profile_csv("a\n\nx\n", high_null_threshold=0.5)
        self.assertEqual(_kinds(r, "high_null"), [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_type_drift_reported_with_exact_line(self):
        r = profile_csv("n\n1\n2\nthree\n4\n")
        self.assertEqual(
            _kinds(r, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "n",
                    "index": 1,
                    "value": "three",
                    "expected_type": "int",
                    "actual_type": "string",
                }
            ],
        )

    def test_float_in_int_column_is_drift(self):
        r = profile_csv("n\n1\n2\n3.5\n")
        drift = _kinds(r, "type_drift")
        self.assertEqual([(d["line"], d["actual_type"]) for d in drift], [(4, "float")])

    def test_int_in_float_column_is_not_drift(self):
        r = profile_csv("n\n1.5\n2\n3.5\n")
        self.assertEqual(_kinds(r, "type_drift"), [])

    def test_date_drift_in_date_column(self):
        r = profile_csv("d\n2024-01-01\n2024-01-02\nnot-a-date\n")
        self.assertEqual([d["line"] for d in _kinds(r, "type_drift")], [4])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self):
        r = profile_csv("")
        self.assertEqual(r["header"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["anomalies"], [])

    def test_whitespace_only_text(self):
        self.assertEqual(profile_csv("  \n\n")["columns"], [])

    def test_header_only(self):
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in r["columns"]], [0.0, 0.0])
        self.assertEqual(r["anomalies"], [])

    def test_all_null_column(self):
        r = profile_csv("a,b\n,1\n,2\n")
        c = _col(r, "a")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertIsNone(c["min"])
        self.assertIsNone(_col(r, "a")["dominant_type"])


class TestReportShape(unittest.TestCase):
    TEXT = "z,a,m\n3,2024-01-01,x\n1,2024-01-02,\nbad,2024-01-03,y,extra\n"

    def test_columns_in_header_order(self):
        r = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in r["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in r["columns"]], [1, 2, 3])

    def test_report_is_json_serializable_and_deterministic(self):
        first = profile_csv(self.TEXT)
        second = profile_csv(self.TEXT)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_anomalies_sorted_by_line(self):
        r = profile_csv(self.TEXT)
        lines = [a["line"] for a in r["anomalies"]]
        self.assertEqual(lines, sorted(lines))
        self.assertIn(4, lines)


if __name__ == "__main__":
    unittest.main()
