import json
import unittest

from repo_ready.csv_profiler_d25o6b_063 import classify_value, profile_csv


def _col(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_each_kind_classified(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e5"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("false"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertEqual(classify_value("1e999"), "string")

    def test_mixed_types_column_takes_majority(self) -> None:
        report = profile_csv("v\n1\n2\n3\nx\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["drift_count"], 1)
        self.assertEqual(report["type_drift"][0]["value"], "x")
        self.assertEqual(report["type_drift"][0]["actual_type"], "string")

    def test_int_counts_as_float_once_column_holds_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        col = _col(report, "v")
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["drift_count"], 0)
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 3.0)

    def test_short_column_drift_reported_with_line(self) -> None:
        report = profile_csv("v\n1\n2\nx\n3\n")
        self.assertEqual(_col(report, "v")["type"], "int")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["type_drift"]],
            [(4, "x")],
        )

    def test_bool_and_date_columns(self) -> None:
        report = profile_csv("flag,day\ntrue,2024-01-01\nFalse,2024-03-15\n")
        flag = _col(report, "flag")
        day = _col(report, "day")
        self.assertEqual(flag["type"], "bool")
        self.assertIsNone(flag["min"])
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual(day["min"], "2024-01-01")
        self.assertEqual(day["max"], "2024-03-15")

    def test_nulls_distinct_and_bounds(self) -> None:
        report = profile_csv("n,s\n5,a\n,a\n-2,\n5,b\n")
        n = _col(report, "n")
        self.assertEqual(n["null_count"], 1)
        self.assertEqual(n["null_rate"], 0.25)
        self.assertEqual(n["distinct_count"], 2)
        self.assertEqual((n["min"], n["max"]), (-2, 5))
        s = _col(report, "s")
        self.assertEqual(s["null_count"], 1)
        self.assertEqual(s["distinct_count"], 2)
        self.assertEqual((s["min"], s["max"]), ("a", "b"))


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_reported_with_exact_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            report["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_short_row_missing_cell_counts_as_null(self) -> None:
        report = profile_csv("a,b\n1,x\n2\n")
        self.assertEqual(_col(report, "b")["null_count"], 1)

    def test_multiline_quoted_field_keeps_physical_line_numbers(self) -> None:
        report = profile_csv('a,b\n"x\ny",1\n2\n')
        self.assertEqual(
            report["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}]
        )

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        report = profile_csv("a,b\n\n1,2\n3\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["ragged_rows"][0]["line"], 4)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_headers_reported(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["duplicate_headers"],
            [{"name": "id", "positions": [1, 3], "line": 1}],
        )

    def test_duplicate_columns_still_profiled_by_position(self) -> None:
        report = profile_csv("id,id\n1,x\n2,y\n")
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2])
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][1]["type"], "string")

    def test_no_duplicates_reports_empty_list(self) -> None:
        self.assertEqual(profile_csv("a,b\n1,2\n")["duplicate_headers"], [])


class TestHighNullAndDialect(unittest.TestCase):
    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(report["high_null_columns"], ["b"])
        self.assertTrue(_col(report, "b")["high_null"])
        self.assertFalse(_col(report, "a")["high_null"])

    def test_high_null_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", null_threshold=0.9)
        self.assertEqual(report["high_null_columns"], [])

    def test_semicolon_dialect_detected(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n4;5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b", "c"])

    def test_explicit_delimiter_overrides_detection(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="::")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["type_drift"], [])
        self.assertEqual(report["ragged_rows"], [])

    def test_only_blank_lines(self) -> None:
        self.assertEqual(profile_csv("\n\n\n")["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])

    def test_all_null_column_is_high_null(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        self.assertEqual(_col(report, "b")["null_rate"], 1.0)
        self.assertEqual(report["high_null_columns"], ["b"])


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_inferred(self) -> None:
        report = profile_csv("d\n2020-01-31\n1999-12-01\n")
        col = _col(report, "d")
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("1999-12-01", "2020-01-31"))

    def test_invalid_calendar_date_is_string_drift(self) -> None:
        report = profile_csv("d\n2020-01-31\n2020-02-30\n2021-05-05\n")
        self.assertEqual(_col(report, "d")["type"], "iso_date")
        self.assertEqual(report["type_drift"][0]["line"], 3)
        self.assertEqual(report["type_drift"][0]["actual_type"], "string")

    def test_non_iso_date_format_is_drift(self) -> None:
        report = profile_csv("d\n2020-01-31\n2020-01-02\n31/01/2020\n")
        self.assertEqual(
            [(d["line"], d["value"]) for d in report["type_drift"]],
            [(4, "31/01/2020")],
        )


class TestReportShape(unittest.TestCase):
    def test_json_serializable_and_deterministic(self) -> None:
        text = "z,a,m\n1,2.5,x\n,3,\n2,1,2024-01-01\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        encoded = json.dumps(first)
        self.assertEqual(json.loads(encoded), first)

    def test_columns_in_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])

    def test_drift_sorted_by_line_then_position(self) -> None:
        report = profile_csv("a,b\n1,2\nx,y\n3,z\n")
        keys = [(d["line"], d["position"]) for d in report["type_drift"]]
        self.assertEqual(keys, [(2, 2), (3, 1)])


if __name__ == "__main__":
    unittest.main()
