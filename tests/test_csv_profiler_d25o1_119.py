import json
import unittest

from repo_ready.csv_profiler_d25o1_119 import (
    ANOMALY_KINDS,
    HIGH_NULL_THRESHOLD,
    INFERRED_TYPES,
    profile_csv,
)

MIXED = (
    "id,name,score,active,joined\n"
    "1,ann,2.5,true,2024-01-02\n"
    "2,bob,3,false,2024-03-04\n"
    "3,,4.25,yes,2023-12-31\n"
)


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report):
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_and_stats(self) -> None:
        report = profile_csv(MIXED)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [c["name"] for c in report["columns"]],
            ["id", "name", "score", "active", "joined"],
        )
        self.assertEqual(
            [c["inferred_type"] for c in report["columns"]],
            ["int", "string", "float", "bool", "iso_date"],
        )

    def test_int_column_bounds_and_distinct(self) -> None:
        c = column(profile_csv(MIXED), "id")
        self.assertEqual(c["index"], 0)
        self.assertEqual(c["null_count"], 0)
        self.assertEqual(c["null_rate"], 0.0)
        self.assertEqual(c["distinct_count"], 3)
        self.assertEqual((c["min"], c["max"]), (1, 3))

    def test_string_column_with_null(self) -> None:
        c = column(profile_csv(MIXED), "name")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["null_rate"], 0.3333)
        self.assertEqual(c["distinct_count"], 2)
        self.assertEqual((c["min"], c["max"]), ("ann", "bob"))

    def test_float_column_bounds(self) -> None:
        c = column(profile_csv(MIXED), "score")
        self.assertEqual((c["min"], c["max"]), (2.5, 4.25))
        self.assertEqual(c["distinct_count"], 3)

    def test_bool_column_bounds_are_lexicographic(self) -> None:
        c = column(profile_csv(MIXED), "active")
        self.assertEqual(c["distinct_count"], 3)
        self.assertEqual((c["min"], c["max"]), ("false", "yes"))

    def test_iso_date_bounds(self) -> None:
        c = column(profile_csv(MIXED), "joined")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-03-04"))

    def test_zero_one_column_is_int(self) -> None:
        c = column(profile_csv("flag\n0\n1\n1\n"), "flag")
        self.assertEqual(c["inferred_type"], "int")
        self.assertEqual((c["min"], c["max"]), (0, 1))

    def test_true_false_column_is_bool(self) -> None:
        c = column(profile_csv("ok\nTRUE\nfalse\n"), "ok")
        self.assertEqual(c["inferred_type"], "bool")

    def test_invalid_iso_date_is_string(self) -> None:
        c = column(profile_csv("d\n2024-02-30\n2024-01-01\n"), "d")
        self.assertEqual(c["inferred_type"], "string")
        self.assertEqual((c["min"], c["max"]), ("2024-01-01", "2024-02-30"))

    def test_strict_iso_shape_only(self) -> None:
        c = column(profile_csv("d\n2024-1-02\n2024-1-03\n"), "d")
        self.assertEqual(c["inferred_type"], "string")

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        c = column(report, "b")
        self.assertEqual(c["inferred_type"], "string")
        self.assertEqual(c["null_count"], 2)
        self.assertEqual(c["null_rate"], 1.0)
        self.assertEqual(c["distinct_count"], 0)
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_known_types_constant(self) -> None:
        self.assertEqual(INFERRED_TYPES, ("int", "float", "bool", "iso_date", "string"))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_physical_lines(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n")
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "row has 1 cells, header has 2")

    def test_ragged_line_after_multiline_record(self) -> None:
        report = profile_csv('h1,h2\n"multi\nline",1\n5\n')
        self.assertEqual(kinds(report), [("ragged_row", 4)])

    def test_duplicate_header_reported_once(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        self.assertEqual(report["anomalies"][0]["column"], "x")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,4\n")
        self.assertEqual(kinds(report), [("high_null_column", 1)])
        self.assertEqual(report["anomalies"][0]["column"], "b")
        self.assertEqual(HIGH_NULL_THRESHOLD, 0.5)

    def test_null_rate_at_threshold_is_not_high(self) -> None:
        report = profile_csv("a,b\n1,\n2,4\n")
        self.assertEqual(kinds(report), [])

    def test_type_drift_line_number(self) -> None:
        report = profile_csv("n\n1\n2\n3\n4\nx\n")
        c = column(report, "n")
        self.assertEqual(c["inferred_type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 6)])
        self.assertEqual(report["anomalies"][0]["column"], "n")
        self.assertEqual((c["min"], c["max"]), (1, 4))

    def test_no_drift_when_all_values_match(self) -> None:
        self.assertEqual(kinds(profile_csv("n\n1\n2\n")), [])

    def test_anomalies_sorted_by_line(self) -> None:
        report = profile_csv("n\n1\n2\n3\n4\nx\n5,6\n")
        self.assertEqual(kinds(report), [("type_drift", 6), ("ragged_row", 7)])

    def test_anomaly_kinds_constant(self) -> None:
        self.assertEqual(
            ANOMALY_KINDS,
            ("ragged_row", "duplicate_header", "high_null_column", "type_drift"),
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_non_string_input_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_newline_style_detected(self) -> None:
        self.assertEqual(profile_csv("a\r\n1\r\n")["dialect"]["newline"], "\r\n")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["newline"], "\n")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(MIXED + "4,dan,1,no,2022-05-05\n")
        second = profile_csv(MIXED + "4,dan,1,no,2022-05-05\n")
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
