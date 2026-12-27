import json
import unittest

from repo_ready.csv_profiler_d27n2_077 import profile_csv, to_json


def _col(report, name):
    matches = [c for c in report["columns"] if c["name"] == name]
    assert len(matches) == 1, name
    return matches[0]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_each_column(self):
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,hello\n2,2.5,False,2024-02-03,world\n"
        report = profile_csv(text)
        self.assertEqual(_col(report, "i")["type"], "int")
        self.assertEqual(_col(report, "f")["type"], "float")
        self.assertEqual(_col(report, "b")["type"], "bool")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(_col(report, "s")["type"], "string")
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_int_counts_as_float_once_float_present(self):
        report = profile_csv("x\n1\n2.5\n3\n")
        col = _col(report, "x")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_most_common_type_decides_and_others_are_drift(self):
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "n")["type"], "int")
        self.assertEqual(
            report["findings"]["type_drift"],
            [{"line": 4, "column": "n", "index": 0, "value": "x", "expected": "int", "actual": "string"}],
        )

    def test_short_column_drift_is_reported(self):
        # 1, 2, x, 3: the single x is drift even though the column is short.
        report = profile_csv("v\n1\n2\nx\n3\n")
        drift = report["findings"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "x")])

    def test_tie_resolves_toward_general_type(self):
        report = profile_csv("v\n1\ntrue\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [3])

    def test_string_dominant_column_flags_numeric_cells_as_drift(self):
        report = profile_csv("v\na\nb\n7\n")
        self.assertEqual(_col(report, "v")["type"], "string")
        self.assertEqual([d["line"] for d in report["findings"]["type_drift"]], [4])

    def test_iso_date_is_strict_and_bounds_are_chronological(self):
        report = profile_csv("d\n2024-03-01\n2023-12-31\n2024-02-29\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-12-31")
        self.assertEqual(col["max"], "2024-03-01")

    def test_invalid_iso_date_is_string(self):
        report = profile_csv("d\n2024-02-29\n2024-02-30\n2024-02-28\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        drift = report["findings"]["type_drift"]
        self.assertEqual([(d["line"], d["actual"]) for d in drift], [(3, "string")])

    def test_stats_null_distinct_and_bounds(self):
        report = profile_csv("a,b\n3,x\n1,x\n,\n2,y\n")
        a = _col(report, "a")
        self.assertEqual(a["null_count"], 1)
        self.assertEqual(a["null_rate"], 0.25)
        self.assertEqual(a["distinct_count"], 3)
        self.assertEqual((a["min"], a["max"]), (1, 3))
        b = _col(report, "b")
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual((b["min"], b["max"]), ("x", "y"))


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["findings"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_short_row_missing_cells_are_empty_cells_with_line(self):
        report = profile_csv("a,b,c\n1,2,3\n4,5\n")
        self.assertEqual(_col(report, "c")["empty_cell_lines"], [3])
        self.assertEqual(_col(report, "c")["null_count"], 1)
        self.assertEqual(_col(report, "a")["empty_cell_lines"], [])

    def test_short_row_missing_cells_not_drift(self):
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(report["findings"]["type_drift"], [])

    def test_extra_cells_ignored_for_columns(self):
        report = profile_csv("a\n1\n2,zzz\n")
        self.assertEqual(_col(report, "a")["type"], "int")
        self.assertEqual(report["findings"]["type_drift"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported_with_header_line(self):
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["findings"]["duplicate_headers"],
            [{"name": "id", "column_indexes": [0, 2], "line": 1}],
        )

    def test_duplicate_header_columns_profiled_separately(self):
        report = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1])
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][1]["type"], "string")

    def test_header_line_after_blank_lines(self):
        report = profile_csv("\n\nid,name,id\n1,a,2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(report["findings"]["duplicate_headers"][0]["line"], 3)


class TestEmptyCellsAndHighNull(unittest.TestCase):
    def test_empty_cell_lines_include_header_line_context(self):
        report = profile_csv("a,b\n1,\n,2\n3,\n")
        b = _col(report, "b")
        self.assertEqual(b["header_line"], 1)
        self.assertEqual(b["empty_cell_lines"], [2, 4])
        self.assertEqual(_col(report, "a")["empty_cell_lines"], [3])

    def test_whitespace_only_cell_is_empty(self):
        report = profile_csv("a\n  \n1\n")
        self.assertEqual(_col(report, "a")["empty_cell_lines"], [2])

    def test_high_null_column_flagged(self):
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.5)
        self.assertEqual(
            report["findings"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.666667}],
        )

    def test_high_null_threshold_is_configurable(self):
        report = profile_csv("a\n1\n\n", high_null_threshold=0.9)
        self.assertEqual(report["findings"]["high_null_columns"], [])


class TestDeterminismAndEmpty(unittest.TestCase):
    def test_empty_input(self):
        report = profile_csv("")
        self.assertIsNone(report["header_line"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["findings"]["ragged_rows"], [])

    def test_header_only_input(self):
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(_col(report, "a")["null_rate"], 0.0)

    def test_columns_sorted_by_position(self):
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_semicolon_dialect_sniffed(self):
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(_col(report, "b")["type"], "int")

    def test_quoted_multiline_record_reported_at_start_line(self):
        report = profile_csv('a,b\n1,"x\ny"\n2,\n')
        self.assertEqual(_col(report, "b")["empty_cell_lines"], [4])
        self.assertEqual(report["row_count"], 2)

    def test_report_is_json_serializable_and_stable(self):
        text = "a,b\n1,2020-01-01\n,x\n1.5\n"
        first = to_json(profile_csv(text))
        second = to_json(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), json.loads(json.dumps(profile_csv(text))))


if __name__ == "__main__":
    unittest.main()
