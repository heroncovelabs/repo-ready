import json
import unittest

from repo_ready.csv_profiler_d25o6a_063 import COLUMN_TYPES, profile_csv_text

MIXED = (
    "id,name,score,active,joined\n"
    "1,ann,1.5,true,2024-01-02\n"
    "2,bob,2,false,2024-02-03\n"
    "3,,3.25,yes,2024-03-04\n"
)


def by_name(report: dict) -> dict:
    return {c["name"]: c for c in report["columns"]}


class TestMixedTypes(unittest.TestCase):
    def test_column_types_and_order(self) -> None:
        report = profile_csv_text(MIXED)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "score", "active", "joined"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])
        types = {c["name"]: c["type"] for c in report["columns"]}
        self.assertEqual(
            types,
            {"id": "int", "name": "string", "score": "float", "active": "bool", "joined": "iso_date"},
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(report["anomalies"], [])

    def test_int_bounds_and_distinct(self) -> None:
        col = by_name(profile_csv_text(MIXED))["id"]
        self.assertEqual(col["min"], 1)
        self.assertEqual(col["max"], 3)
        self.assertEqual(col["distinct_count"], 3)
        self.assertEqual(col["null_count"], 0)
        self.assertEqual(col["null_rate"], 0.0)

    def test_float_bounds(self) -> None:
        col = by_name(profile_csv_text(MIXED))["score"]
        self.assertEqual(col["min"], 1.5)
        self.assertEqual(col["max"], 3.25)
        self.assertEqual(col["distinct_count"], 3)

    def test_string_nulls_and_bounds(self) -> None:
        col = by_name(profile_csv_text(MIXED))["name"]
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["null_rate"], 0.333333)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual(col["min"], "ann")
        self.assertEqual(col["max"], "bob")

    def test_bool_bounds(self) -> None:
        col = by_name(profile_csv_text(MIXED))["active"]
        self.assertEqual(col["min"], "false")
        self.assertEqual(col["max"], "true")
        self.assertEqual(col["distinct_count"], 3)

    def test_iso_date_bounds(self) -> None:
        col = by_name(profile_csv_text(MIXED))["joined"]
        self.assertEqual(col["min"], "2024-01-02")
        self.assertEqual(col["max"], "2024-03-04")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = profile_csv_text(MIXED)
        second = profile_csv_text(MIXED)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        self.assertEqual(set(COLUMN_TYPES), {"int", "float", "bool", "iso_date", "string"})


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self) -> None:
        report = profile_csv_text("a,b\n1,2\n3\n4,5,6\n")
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 2, "actual": 1},
                {"kind": "ragged_row", "line": 4, "expected": 2, "actual": 3},
            ],
        )
        self.assertEqual(report["row_count"], 1)

    def test_line_numbers_after_quoted_multiline_field(self) -> None:
        report = profile_csv_text('a,b\n"x\ny",1\n3\n')
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(ragged, [{"kind": "ragged_row", "line": 4, "expected": 2, "actual": 1}])

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        report = profile_csv_text("a\n\n1\n2,3\n")
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(ragged, [{"kind": "ragged_row", "line": 4, "expected": 1, "actual": 2}])
        self.assertEqual(report["row_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_reported_once_on_header_line(self) -> None:
        report = profile_csv_text("x,y,x\n1,2,3\n")
        dups = [a for a in report["anomalies"] if a["kind"] == "duplicate_header"]
        self.assertEqual(dups, [{"kind": "duplicate_header", "line": 1, "column": "x"}])
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])

    def test_empty_header_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv_text("a,,c\n1,2,3\n")


class TestNullsAndDrift(unittest.TestCase):
    def test_high_null_column_reported(self) -> None:
        report = profile_csv_text("a,b\n1,\n2,\n3,x\n")
        high = [a for a in report["anomalies"] if a["kind"] == "high_null"]
        self.assertEqual(
            high,
            [{"kind": "high_null", "line": 1, "column": "b", "null_rate": 0.666667}],
        )

    def test_null_rate_at_threshold_not_reported(self) -> None:
        report = profile_csv_text("a,b\n1,\n2,x\n")
        self.assertEqual([a for a in report["anomalies"] if a["kind"] == "high_null"], [])

    def test_custom_high_null_rate(self) -> None:
        report = profile_csv_text("a,b\n1,\n2,x\n", high_null_rate=0.4)
        high = [a for a in report["anomalies"] if a["kind"] == "high_null"]
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")

    def test_type_drift_row_has_exact_line(self) -> None:
        report = profile_csv_text("n\n1\n2\nthree\n4\n5\n6\n7\n8\n9\n")
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual(
            drift,
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "n",
                    "expected": "int",
                    "value": "three",
                }
            ],
        )
        self.assertEqual(by_name(report)["n"]["type"], "string")

    def test_no_dominant_type_means_no_drift(self) -> None:
        report = profile_csv_text("n\n1\nx\n")
        self.assertEqual([a for a in report["anomalies"] if a["kind"] == "type_drift"], [])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv_text("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_blank_lines_only(self) -> None:
        report = profile_csv_text("\n\n   \n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv_text("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        for col in report["columns"]:
            self.assertEqual(col["type"], "string")
            self.assertEqual(col["null_rate"], 0.0)
            self.assertEqual(col["distinct_count"], 0)
            self.assertIsNone(col["min"])
            self.assertIsNone(col["max"])

    def test_all_null_column_has_no_bounds(self) -> None:
        col = by_name(profile_csv_text("a,b\n1,\n2,\n"))["b"]
        self.assertEqual(col["null_count"], 2)
        self.assertEqual(col["null_rate"], 1.0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv_text(None)  # type: ignore[arg-type]
        for bad in (-0.1, 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv_text("a\n1\n", high_null_rate=bad)


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates(self) -> None:
        col = by_name(profile_csv_text("d\n2024-02-29\n2024-12-31\n"))["d"]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2024-02-29")
        self.assertEqual(col["max"], "2024-12-31")

    def test_impossible_date_is_string(self) -> None:
        col = by_name(profile_csv_text("d\n2024-02-29\n2023-02-29\n"))["d"]
        self.assertEqual(col["type"], "string")

    def test_month_thirteen_is_string(self) -> None:
        col = by_name(profile_csv_text("d\n2024-13-01\n"))["d"]
        self.assertEqual(col["type"], "string")

    def test_slash_dates_are_string(self) -> None:
        col = by_name(profile_csv_text("d\n2024/01/02\n"))["d"]
        self.assertEqual(col["type"], "string")


if __name__ == "__main__":
    unittest.main()
