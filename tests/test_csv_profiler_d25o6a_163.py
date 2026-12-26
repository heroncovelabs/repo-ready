import json
import unittest

from repo_ready.csv_profiler_d25o6a_163 import profile_csv


def col(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_int_column_inferred_with_bounds(self) -> None:
        r = profile_csv("a\n1\n2\n3\n")
        c = col(r, "a")
        self.assertEqual(c["type"], "int")
        self.assertEqual((c["min"], c["max"]), (1, 3))
        self.assertEqual(c["distinct_count"], 3)

    def test_float_column_absorbs_ints(self) -> None:
        r = profile_csv("a\n1\n2.5\n3\n")
        c = col(r, "a")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.0, 3.0))
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_bool_column(self) -> None:
        r = profile_csv("flag\ntrue\nFALSE\ntrue\n")
        c = col(r, "flag")
        self.assertEqual(c["type"], "bool")
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])
        self.assertEqual(c["distinct_count"], 2)

    def test_string_column(self) -> None:
        r = profile_csv("name\nbob\nalice\n")
        c = col(r, "name")
        self.assertEqual(c["type"], "string")
        self.assertEqual((c["min"], c["max"]), ("alice", "bob"))

    def test_drift_reported_with_line_in_short_column(self) -> None:
        r = profile_csv("a\n1\n2\nx\n3\n")
        self.assertEqual(col(r, "a")["type"], "int")
        drift = r["anomalies"]["type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["observed_type"], "string")
        self.assertEqual(drift[0]["expected_type"], "int")
        self.assertEqual(col(r, "a")["drift_count"], 1)

    def test_drift_in_two_row_column(self) -> None:
        r = profile_csv("a\n1\n2\nx\n")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [4])

    def test_null_cells_counted_not_drift(self) -> None:
        r = profile_csv("a,b\n1,\n,x\n2,\n")
        a, b = col(r, "a"), col(r, "b")
        self.assertEqual((a["null_count"], a["null_rate"]), (1, round(1 / 3, 6)))
        self.assertEqual((b["null_count"], b["null_rate"]), (2, round(2 / 3, 6)))
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_high_null_column_flagged(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n")
        flagged = r["anomalies"]["high_null_columns"]
        self.assertEqual([f["column"] for f in flagged], ["b"])
        self.assertEqual(flagged[0]["index"], 2)

    def test_high_null_threshold_is_configurable(self) -> None:
        r = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.9)
        self.assertEqual(r["anomalies"]["high_null_columns"], [])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self) -> None:
        r = profile_csv("a,b\n1,2\n3\n4,5,6\n7,8\n")
        ragged = r["anomalies"]["ragged_rows"]
        self.assertEqual(
            ragged,
            [
                {"line": 3, "expected_fields": 2, "actual_fields": 1},
                {"line": 4, "expected_fields": 2, "actual_fields": 3},
            ],
        )

    def test_ragged_rows_excluded_from_column_stats(self) -> None:
        r = profile_csv("a,b\n1,2\n99\n")
        c = col(r, "a")
        self.assertEqual(c["null_count"], 0)
        self.assertEqual(c["max"], 1)
        self.assertEqual(r["row_count"], 2)

    def test_multiline_quoted_field_keeps_physical_line_numbers(self) -> None:
        r = profile_csv('a,b\n"x\ny",1\n5\n')
        self.assertEqual(r["anomalies"]["ragged_rows"][0]["line"], 4)

    def test_blank_lines_are_skipped(self) -> None:
        r = profile_csv("a,b\n\n1,2\n\n")
        self.assertEqual(r["row_count"], 1)
        self.assertEqual(r["anomalies"]["ragged_rows"], [])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicates_listed_with_columns(self) -> None:
        r = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            r["anomalies"]["duplicate_headers"],
            [{"name": "id", "columns": [1, 3]}],
        )

    def test_columns_kept_in_header_order_despite_duplicates(self) -> None:
        r = profile_csv("x,x\n1,a\n2,b\n")
        self.assertEqual([c["index"] for c in r["columns"]], [1, 2])
        self.assertEqual([c["name"] for c in r["columns"]], ["x", "x"])
        self.assertEqual(col(r, "x"), r["columns"][0])  # first match
        self.assertEqual(r["columns"][1]["type"], "string")

    def test_no_duplicates_reported_when_unique(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["anomalies"]["duplicate_headers"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        r = profile_csv("")
        self.assertEqual(r["header"], [])
        self.assertEqual(r["columns"], [])
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(r["anomalies"]["ragged_rows"], [])

    def test_header_only(self) -> None:
        r = profile_csv("a,b\n")
        self.assertEqual(r["row_count"], 0)
        self.assertEqual(len(r["columns"]), 2)
        c = col(r, "a")
        self.assertEqual((c["null_rate"], c["distinct_count"], c["min"], c["max"]), (0.0, 0, None, None))
        self.assertEqual(r["anomalies"]["high_null_columns"], [])

    def test_all_null_column(self) -> None:
        r = profile_csv("a,b\n,1\n,2\n")
        c = col(r, "a")
        self.assertEqual(c["null_rate"], 1.0)
        self.assertEqual(c["type"], "string")
        self.assertEqual([h["column"] for h in r["anomalies"]["high_null_columns"]], ["a"])

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self) -> None:
        r = profile_csv("d\n2024-01-05\n2023-12-31\n")
        c = col(r, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-01-05"))

    def test_invalid_calendar_date_is_string(self) -> None:
        r = profile_csv("d\n2024-02-30\n2024-01-05\n2024-01-06\n")
        self.assertEqual(col(r, "d")["type"], "iso_date")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [2])

    def test_date_drift_against_string_column(self) -> None:
        r = profile_csv("d\nfoo\nbar\n2024-01-01\n")
        self.assertEqual(col(r, "d")["type"], "string")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [4])


class TestReportShape(unittest.TestCase):
    TEXT = (
        "id,when,score,ok,name\n"
        "1,2024-01-01,1.5,true,ann\n"
        "2,2024-02-01,x,false,bo\n"
        "3,2024-03-01,2.0,true,cy\n"
    )

    def test_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(self.TEXT)
        second = profile_csv(self.TEXT)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_columns_in_header_order_with_expected_types(self) -> None:
        r = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in r["columns"]], ["id", "when", "score", "ok", "name"])
        self.assertEqual([c["type"] for c in r["columns"]], ["int", "iso_date", "float", "bool", "string"])
        self.assertEqual(r["header"], ["id", "when", "score", "ok", "name"])

    def test_drift_line_for_score_column(self) -> None:
        r = profile_csv(self.TEXT)
        self.assertEqual(
            r["anomalies"]["type_drift"],
            [{"line": 3, "column": "score", "observed_type": "string", "expected_type": "float"}],
        )

    def test_custom_delimiter(self) -> None:
        r = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(r["delimiter"], ";")
        self.assertEqual(col(r, "b")["type"], "int")

    def test_invalid_delimiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", delimiter=",,")


class TestDriftRule(unittest.TestCase):
    def test_dominant_type_decides_not_first_cell(self) -> None:
        r = profile_csv("a\nx\n1\n2\n3\n")
        self.assertEqual(col(r, "a")["type"], "int")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [2])

    def test_int_counts_as_float_once_float_present(self) -> None:
        r = profile_csv("a\n1\n2\n3\n1.5\n")
        self.assertEqual(col(r, "a")["type"], "float")
        self.assertEqual(r["anomalies"]["type_drift"], [])

    def test_tie_resolves_to_string(self) -> None:
        r = profile_csv("a\n1\nx\n")
        self.assertEqual(col(r, "a")["type"], "string")
        self.assertEqual([d["line"] for d in r["anomalies"]["type_drift"]], [2])


if __name__ == "__main__":
    unittest.main()
