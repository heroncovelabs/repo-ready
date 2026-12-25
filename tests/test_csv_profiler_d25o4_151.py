import json
import unittest

from repo_ready.csv_profiler_d25o4_151 import infer_type, profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestInferType(unittest.TestCase):
    def test_each_type(self) -> None:
        cases = {
            "42": "int",
            "-3": "int",
            "1.5": "float",
            "1e3": "float",
            "True": "bool",
            "FALSE": "bool",
            "2024-05-06": "iso_date",
            "abc": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(infer_type(value), expected)

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(infer_type(" 7 "), "int")

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            infer_type(7)  # type: ignore[arg-type]


class TestProfileMixedTypes(unittest.TestCase):
    TEXT = (
        "id,name,score,active,joined\n"
        "1,alice,1.5,true,2024-01-02\n"
        "2,bob,,false,2024-02-03\n"
        "3,,2.25,true,2023-12-31\n"
    )

    def test_column_profiles(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual(report["header"], ["id", "name", "score", "active", "joined"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(
            column(report, "id"),
            {"index": 0, "name": "id", "type": "int", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 3, "min": 1, "max": 3},
        )
        self.assertEqual(
            column(report, "name"),
            {"index": 1, "name": "name", "type": "string", "null_count": 1,
             "null_rate": 0.333333, "distinct_count": 2, "min": "alice", "max": "bob"},
        )
        self.assertEqual(
            column(report, "score"),
            {"index": 2, "name": "score", "type": "float", "null_count": 1,
             "null_rate": 0.333333, "distinct_count": 2, "min": 1.5, "max": 2.25},
        )
        self.assertEqual(
            column(report, "active"),
            {"index": 3, "name": "active", "type": "bool", "null_count": 0,
             "null_rate": 0.0, "distinct_count": 2, "min": None, "max": None},
        )
        self.assertEqual(
            column(report, "joined"),
            {"index": 4, "name": "joined", "type": "iso_date", "null_count": 0,
             "null_rate": 0.0, "distinct_count": 3, "min": "2023-12-31", "max": "2024-02-03"},
        )

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], report["header"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(self.TEXT)
        self.assertEqual(first, profile_csv(self.TEXT))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_dialect_detection(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual(
            report["dialect"],
            {"delimiter": ",", "quotechar": '"', "line_terminator": "LF"},
        )

    def test_semicolon_and_crlf_dialect(self) -> None:
        report = profile_csv("a;b\r\n1;2\r\n3;4\r\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["dialect"]["line_terminator"], "CRLF")
        self.assertEqual(column(report, "a")["max"], 3)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_line_numbers(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "detail": "expected 3 fields, got 2"},
                {"kind": "ragged_row", "line": 4, "detail": "expected 3 fields, got 4"},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "a")["distinct_count"], 1)

    def test_multiline_quoted_field_uses_start_line(self) -> None:
        report = profile_csv('a,b\n"line1\nline2",1\n3\n')
        self.assertEqual(
            report["anomalies"],
            [{"kind": "ragged_row", "line": 4, "detail": "expected 2 fields, got 1"}],
        )


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_header_line(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "duplicate_header", "line": 1, "detail": "duplicate header name 'x'"}],
        )
        self.assertEqual(report["header"], ["x", "y", "x"])


class TestTypeDrift(unittest.TestCase):
    def test_drift_line_is_exact(self) -> None:
        report = profile_csv("n\n1\n2\nx\n3\n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "type_drift", "line": 4, "detail": "column 'n' expected int, got 'x'"}],
        )
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (1, 3))

    def test_string_column_has_no_drift(self) -> None:
        report = profile_csv("s\nabc\n12\n")
        self.assertEqual(column(report, "s")["type"], "string")
        self.assertEqual(report["anomalies"], [])


class TestHighNullColumns(unittest.TestCase):
    def test_high_null_column_flagged(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n")
        self.assertEqual(column(report, "a")["null_count"], 2)
        self.assertEqual(column(report, "a")["null_rate"], 0.666667)
        self.assertEqual(
            report["anomalies"],
            [{"kind": "high_null_column", "line": 1,
              "detail": "column 'a' null rate 0.666667 >= 0.5"}],
        )

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n", high_null_threshold=0.7)
        self.assertEqual(report["anomalies"], [])

    def test_invalid_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold="0.5")  # type: ignore[arg-type]


class TestIsoDates(unittest.TestCase):
    def test_invalid_calendar_date_is_not_iso_date(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-29\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_non_padded_date_is_string(self) -> None:
        self.assertEqual(column(profile_csv("d\n2024-1-5\n"), "d")["type"], "string")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)

    def test_blank_lines_only(self) -> None:
        self.assertEqual(profile_csv("\n\n")["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {"index": 0, "name": "a", "type": "string", "null_count": 0,
             "null_rate": 0.0, "distinct_count": 0, "min": None, "max": None},
        )
        self.assertEqual(report["anomalies"], [])

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
