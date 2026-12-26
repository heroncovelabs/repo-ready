import json
import unittest

from repo_ready.csv_profiler_d25o6b_115 import COLUMN_TYPES, profile_csv


def column(report: dict, name: str) -> dict:
    (match,) = [c for c in report["columns"] if c["name"] == name]
    return match


class TestMixedTypes(unittest.TestCase):
    TEXT = (
        "id,price,active,start,name\n"
        "1,2.5,true,2024-01-02,alpha\n"
        "2,3,false,2024-02-03,beta\n"
        "3,,true,2024-03-04,gamma\n"
    )

    def test_types_nulls_and_bounds(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual(report["rows"], 3)
        self.assertEqual(
            [c["name"] for c in report["columns"]],
            ["id", "price", "active", "start", "name"],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

        self.assertEqual(column(report, "id"), {
            "index": 1, "name": "id", "type": "int", "null_count": 0,
            "null_rate": 0.0, "distinct_count": 3, "min": 1, "max": 3,
        })
        self.assertEqual(column(report, "price"), {
            "index": 2, "name": "price", "type": "float", "null_count": 1,
            "null_rate": 0.333333, "distinct_count": 2, "min": 2.5, "max": 3.0,
        })
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "active")["distinct_count"], 2)
        self.assertIsNone(column(report, "active")["min"])
        self.assertIsNone(column(report, "active")["max"])
        self.assertEqual(column(report, "start")["type"], "iso_date")
        self.assertEqual(column(report, "start")["min"], "2024-01-02")
        self.assertEqual(column(report, "start")["max"], "2024-03-04")
        self.assertEqual(column(report, "name")["type"], "string")
        self.assertIsNone(column(report, "name")["min"])
        self.assertEqual(report["anomalies"], [])

    def test_all_types_are_known(self) -> None:
        report = profile_csv(self.TEXT)
        for col in report["columns"]:
            self.assertIn(col["type"], COLUMN_TYPES)

    def test_json_round_trip_is_stable(self) -> None:
        report = profile_csv(self.TEXT)
        encoded = json.dumps(report, sort_keys=True)
        self.assertEqual(json.loads(encoded), report)
        self.assertEqual(encoded, json.dumps(profile_csv(self.TEXT), sort_keys=True))


class TestDialect(unittest.TestCase):
    def test_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["rows"], 1)

    def test_tab_delimiter(self) -> None:
        report = profile_csv("a\tb\n1\t2\n")
        self.assertEqual(report["dialect"]["delimiter"], "\t")

    def test_single_quote_char(self) -> None:
        report = profile_csv("a,b\n'x',1\n")
        self.assertEqual(report["dialect"]["quotechar"], "'")
        self.assertEqual(column(report, "a")["distinct_count"], 1)

    def test_line_terminator(self) -> None:
        self.assertEqual(profile_csv("a,b\r\n1,2\r\n")["dialect"]["line_terminator"], "CRLF")
        self.assertEqual(profile_csv("a,b\n1,2\n")["dialect"]["line_terminator"], "LF")
        self.assertEqual(profile_csv("a,b")["dialect"]["line_terminator"], "none")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["anomalies"], [
            {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
            {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
        ])

    def test_ragged_rows_excluded_from_stats(self) -> None:
        report = profile_csv("a,b\n1,2\n9\n3,4\n")
        self.assertEqual(report["rows"], 2)
        self.assertEqual(column(report, "a")["max"], 3)

    def test_line_number_after_multiline_quoted_field(self) -> None:
        report = profile_csv('a,b\n"m\nl",1\n2\n')
        self.assertEqual(report["anomalies"], [
            {"kind": "ragged_row", "line": 4, "expected": 2, "actual": 1},
        ])

    def test_blank_lines_are_skipped_but_counted(self) -> None:
        report = profile_csv("a,b\n\n1,2\n1\n")
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["anomalies"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(report["anomalies"], [
            {"kind": "duplicate_header", "line": 1, "name": "x", "columns": [1, 3]},
        ])
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])

    def test_unique_headers_not_reported(self) -> None:
        self.assertEqual(profile_csv("x,y\n1,2\n")["anomalies"], [])


class TestHighNull(unittest.TestCase):
    def test_high_null_column_reported(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n")
        self.assertEqual(column(report, "a")["null_count"], 2)
        self.assertEqual(column(report, "a")["null_rate"], 0.666667)
        self.assertEqual(column(report, "b")["null_rate"], 0.333333)
        self.assertEqual(report["anomalies"], [
            {"kind": "high_null", "line": 1, "name": "a", "null_rate": 0.666667},
        ])

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n", high_null_rate=0.7)
        self.assertEqual(report["anomalies"], [])

    def test_rate_equal_to_threshold_is_high(self) -> None:
        report = profile_csv("a,b\n,1\n2,2\n", high_null_rate=0.5)
        self.assertEqual(report["anomalies"], [
            {"kind": "high_null", "line": 1, "name": "a", "null_rate": 0.5},
        ])


class TestTypeDrift(unittest.TestCase):
    def test_drift_rows_reported_with_lines(self) -> None:
        report = profile_csv("n,v\n1,a\n2,3\nx,4\n")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "v")["type"], "int")
        self.assertEqual(report["anomalies"], [
            {"kind": "type_drift", "line": 2, "name": "v", "value": "a", "expected": "int"},
            {"kind": "type_drift", "line": 4, "name": "n", "value": "x", "expected": "int"},
        ])

    def test_float_column_accepts_ints(self) -> None:
        report = profile_csv("v\n1.5\n2\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual(report["anomalies"], [])

    def test_int_and_float_values_make_a_float_column(self) -> None:
        report = profile_csv("v\n1\n2\n2.5\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual(column(report, "v")["max"], 2.5)
        self.assertEqual(report["anomalies"], [])

    def test_minority_text_in_int_column_is_drift(self) -> None:
        report = profile_csv("v\n1\n2\n3\nabc\n")
        self.assertEqual(column(report, "v")["type"], "int")
        self.assertEqual(report["anomalies"], [
            {"kind": "type_drift", "line": 5, "name": "v", "value": "abc", "expected": "int"},
        ])


class TestIsoDates(unittest.TestCase):
    def test_valid_leap_day(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(column(report, "d")["min"], "2023-12-31")
        self.assertEqual(column(report, "d")["max"], "2024-02-29")

    def test_impossible_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-29\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_non_iso_date_is_string(self) -> None:
        self.assertEqual(column(profile_csv("d\n01/02/2024\n"), "d")["type"], "string")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(profile_csv(""), {
            "dialect": {"delimiter": ",", "quotechar": '"', "line_terminator": "none"},
            "rows": 0,
            "columns": [],
            "anomalies": [],
        })

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n  \n")
        self.assertEqual(report["rows"], 0)
        self.assertEqual(report["columns"], [])

    def test_header_only_gives_string_columns_with_no_rows(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["rows"], 0)
        self.assertEqual(column(report, "a"), {
            "index": 1, "name": "a", "type": "string", "null_count": 0,
            "null_rate": 0.0, "distinct_count": 0, "min": None, "max": None,
        })
        self.assertEqual(report["anomalies"], [])


class TestInvalidArguments(unittest.TestCase):
    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_threshold_out_of_range(self) -> None:
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_rate=bad)

    def test_threshold_wrong_type(self) -> None:
        for bad in ("0.5", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                profile_csv("a\n1\n", high_null_rate=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
