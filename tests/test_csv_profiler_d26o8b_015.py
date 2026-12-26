import json
import unittest

from repo_ready.csv_profiler_d26o8b_015 import profile_csv

MIXED = (
    "id,name,score,active,joined\n"
    "1,ann,1.5,true,2024-01-02\n"
    "2,bob,2,false,2024-02-03\n"
    "3,,3.25,yes,2023-12-31\n"
)


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_column_types_and_bounds(self) -> None:
        report = profile_csv(MIXED)
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "score", "active", "joined"])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string", "float", "bool", "iso_date"])

    def test_int_column(self) -> None:
        c = column(profile_csv(MIXED), "id")
        self.assertEqual((c["index"], c["count"], c["null_count"], c["distinct_count"]), (0, 3, 0, 3))
        self.assertEqual((c["min"], c["max"], c["null_rate"]), (1, 3, 0.0))

    def test_string_column_counts_nulls(self) -> None:
        c = column(profile_csv(MIXED), "name")
        self.assertEqual((c["null_count"], c["distinct_count"]), (1, 2))
        self.assertEqual(c["null_rate"], 0.333333)
        self.assertEqual((c["min"], c["max"]), ("ann", "bob"))

    def test_float_column_accepts_ints(self) -> None:
        c = column(profile_csv(MIXED), "score")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (1.5, 3.25))

    def test_bool_column_has_no_bounds(self) -> None:
        c = column(profile_csv(MIXED), "active")
        self.assertEqual(c["distinct_count"], 3)
        self.assertIsNone(c["min"])
        self.assertIsNone(c["max"])

    def test_no_anomalies_for_clean_data(self) -> None:
        self.assertEqual(profile_csv(MIXED)["anomalies"], [])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = json.dumps(profile_csv(MIXED), sort_keys=True)
        second = json.dumps(profile_csv(MIXED), sort_keys=True)
        self.assertEqual(first, second)


class TestIsoDates(unittest.TestCase):
    def test_iso_date_bounds(self) -> None:
        c = column(profile_csv(MIXED), "joined")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-02-03"))

    def test_invalid_calendar_date_is_string(self) -> None:
        self.assertEqual(column(profile_csv("d\n2024-02-30\n"), "d")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_have_exact_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "column": None, "detail": "expected 3 fields, got 2"},
                {"kind": "ragged_row", "line": 4, "column": None, "detail": "expected 3 fields, got 4"},
            ],
        )

    def test_short_row_counts_missing_field_as_null(self) -> None:
        c = column(profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n"), "c")
        self.assertEqual((c["null_count"], c["type"], c["max"]), (1, "int", 8))


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_header_line(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "column": "x",
                    "detail": "header name 'x' at column 3 is duplicated",
                }
            ],
        )


class TestNullsAndDrift(unittest.TestCase):
    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "high_null_column",
                    "line": None,
                    "column": "a",
                    "detail": "null rate 0.666667 >= threshold 0.5",
                }
            ],
        )

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n", null_threshold=0.7)
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_line_number(self) -> None:
        report = profile_csv("n\n1\n2\nabc\n3\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "type_drift", "line": 4, "column": "n", "detail": "value 'abc' is string, column is int"}],
        )
        self.assertEqual(column(report, "n")["type"], "string")


class TestDialect(unittest.TestCase):
    def test_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["max"], 4)

    def test_tab_delimiter(self) -> None:
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_quoted_field_with_delimiter(self) -> None:
        report = profile_csv('a,b\n"x,y",1\n')
        self.assertEqual(column(report, "a")["max"], "x,y")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_blank_lines_only(self) -> None:
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        c = column(report, "a")
        self.assertEqual((c["type"], c["count"], c["null_rate"], c["min"]), ("empty", 0, 0.0, None))
        self.assertEqual(report["anomalies"], [])

    def test_all_null_column_is_empty_type(self) -> None:
        c = column(profile_csv("a,b\n,1\n,2\n"), "a")
        self.assertEqual((c["type"], c["null_rate"]), ("empty", 1.0))


class TestValidation(unittest.TestCase):
    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_invalid_threshold_raises(self) -> None:
        for bad in (-0.1, 1.5, True, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", null_threshold=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
