import json
import unittest

from repo_ready.csv_profiler_d27n2_013 import (
    ANOMALY_KINDS,
    COLUMN_TYPES,
    profile_csv,
)


def kinds(report):
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestEmptyAndConstants(unittest.TestCase):
    def test_empty_text_yields_empty_report(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 0)

    def test_blank_lines_only_is_empty(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only_has_columns_without_values(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)
        first = report["columns"][0]
        self.assertEqual(first["name"], "a")
        self.assertEqual(first["type"], "string")
        self.assertEqual(first["null_count"], 0)
        self.assertEqual(first["null_rate"], 0.0)
        self.assertIsNone(first["min"])
        self.assertIsNone(first["max"])

    def test_constants(self) -> None:
        self.assertEqual(COLUMN_TYPES, ("int", "float", "bool", "iso_date", "string"))
        self.assertIn("ragged_row", ANOMALY_KINDS)
        self.assertIn("type_drift", ANOMALY_KINDS)

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n1,2\n")  # type: ignore[arg-type]

    def test_invalid_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold="0.5")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold=True)


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,false,2024-03-04,beta\n"
            "3,,TRUE,2023-12-31,alpha\n"
        )
        report = profile_csv(text)
        by_name = {c["name"]: c for c in report["columns"]}
        self.assertEqual(by_name["id"]["type"], "int")
        self.assertEqual(by_name["price"]["type"], "float")
        self.assertEqual(by_name["active"]["type"], "bool")
        self.assertEqual(by_name["joined"]["type"], "iso_date")
        self.assertEqual(by_name["name"]["type"], "string")

    def test_column_order_is_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])

    def test_null_rate_and_distinct_count(self) -> None:
        text = 'v\n1\n""\n1\n3\n'
        (col,) = profile_csv(text)["columns"]
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["null_rate"], 0.25)
        self.assertEqual(col["distinct_count"], 2)
        self.assertEqual(col["min"], 1)
        self.assertEqual(col["max"], 3)

    def test_int_bounds_are_numeric_not_lexicographic(self) -> None:
        (col,) = profile_csv("n\n10\n9\n100\n")["columns"]
        self.assertEqual(col["type"], "int")
        self.assertEqual(col["min"], 9)
        self.assertEqual(col["max"], 100)

    def test_int_and_float_mix_is_float(self) -> None:
        (col,) = profile_csv("x\n1\n2.5\n")["columns"]
        self.assertEqual(col["type"], "float")
        self.assertEqual(col["min"], 1.0)
        self.assertEqual(col["max"], 2.5)

    def test_bool_bounds(self) -> None:
        (col,) = profile_csv("b\ntrue\nfalse\n")["columns"]
        self.assertEqual(col["type"], "bool")
        self.assertEqual(col["min"], "false")
        self.assertEqual(col["max"], "true")

    def test_mixed_text_and_number_is_string(self) -> None:
        (col,) = profile_csv("m\n1\nabc\n")["columns"]
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["min"], "1")
        self.assertEqual(col["max"], "abc")

    def test_all_null_column_is_string_with_no_bounds(self) -> None:
        (col,) = profile_csv('e\n""\n""\n')["columns"]
        self.assertEqual(col["type"], "string")
        self.assertEqual(col["null_count"], 2)
        self.assertEqual(col["null_rate"], 1.0)
        self.assertEqual(col["distinct_count"], 0)
        self.assertIsNone(col["min"])
        self.assertIsNone(col["max"])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_bounds(self) -> None:
        (col,) = profile_csv("d\n2024-02-29\n2023-12-31\n2024-01-01\n")["columns"]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["min"], "2023-12-31")
        self.assertEqual(col["max"], "2024-02-29")

    def test_impossible_calendar_date_is_string(self) -> None:
        (col,) = profile_csv("d\n2023-02-29\n2024-01-01\n")["columns"]
        self.assertEqual(col["type"], "string")

    def test_non_iso_date_is_string(self) -> None:
        (col,) = profile_csv("d\n01/02/2024\n2024-01-01\n")["columns"]
        self.assertEqual(col["type"], "string")


class TestDialect(unittest.TestCase):
    def test_default_dialect_for_comma_input(self) -> None:
        report = profile_csv("a,b\n1,2\n")
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(report["dialect"]["quotechar"], '"')

    def test_semicolon_delimiter_is_sniffed(self) -> None:
        text = "a;b;c\n1;2;3\n4;5;6\n7;8;9\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 3)

    def test_quoted_fields_with_embedded_delimiter(self) -> None:
        text = 'name,city\n"Doe, Jane",Paris\n"Roe, Rich",Rome\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["columns"][0]["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])


class TestRaggedAndHeaders(unittest.TestCase):
    def test_ragged_rows_with_exact_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report),
            [("ragged_row", 3, None), ("ragged_row", 4, None)],
        )
        self.assertEqual(report["anomalies"][0]["detail"], "row has 2 fields, header has 3")
        self.assertEqual(report["anomalies"][1]["detail"], "row has 4 fields, header has 3")

    def test_ragged_rows_excluded_from_column_stats(self) -> None:
        text = "a,b\n1,2\n9\n3,4\n"
        report = profile_csv(text)
        first = report["columns"][0]
        self.assertEqual(first["null_count"], 0)
        self.assertEqual(first["max"], 3)

    def test_blank_lines_do_not_count_as_rows(self) -> None:
        text = "a\n1\n\n2\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_duplicate_headers_reported_at_header_line(self) -> None:
        text = "id,name,id\n1,x,2\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("duplicate_header", 1, "id")])
        self.assertEqual(report["column_count"], 3)
        self.assertEqual(
            [c["name"] for c in report["columns"]], ["id", "name", "id"]
        )

    def test_header_on_later_line_uses_exact_line(self) -> None:
        text = "\n\nx,x,x\n1,2,3\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report),
            [("duplicate_header", 3, "x"), ("duplicate_header", 3, "x")],
        )


class TestTypeDriftAndNulls(unittest.TestCase):
    def test_type_drift_reports_exact_line(self) -> None:
        text = "n,d\n1,2024-01-01\n2,2024-01-02\n3,2024-01-03\n4,oops\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("type_drift", 5, "d")])
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][1]["type"], "iso_date")

    def test_drift_detail_names_value_and_types(self) -> None:
        report = profile_csv("n\n1\n2\nabc\n")
        (finding,) = report["anomalies"]
        self.assertEqual(finding["kind"], "type_drift")
        self.assertEqual(finding["line"], 4)
        self.assertEqual(finding["detail"], "value 'abc' is string, column is int")

    def test_int_within_float_column_is_not_drift(self) -> None:
        report = profile_csv("x\n1.5\n2\n")
        self.assertEqual(report["anomalies"], [])

    def test_high_null_column_flagged_at_header_line(self) -> None:
        text = "a,b\n1,\n2,\n,3\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("high_null_column", 1, "b")])
        self.assertEqual(report["columns"][1]["null_rate"], 0.666667)

    def test_threshold_is_configurable(self) -> None:
        text = "a,b\n1,\n2,3\n"
        self.assertEqual(profile_csv(text)["anomalies"], [])
        report = profile_csv(text, high_null_threshold=0.4)
        self.assertEqual(kinds(report), [("high_null_column", 1, "b")])

    def test_null_rate_exactly_at_threshold_is_not_flagged(self) -> None:
        text = "a\n\n1\n"
        self.assertEqual(profile_csv(text, high_null_threshold=0.5)["anomalies"], [])

    def test_whitespace_only_fields_are_null(self) -> None:
        (col,) = profile_csv('a\n"  "\n1\n')["columns"]
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["type"], "int")


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serialisable_and_stable(self) -> None:
        text = "a,b,a\n1,2024-01-01,x\n2,bad\n\n3,2024-01-03,y,z\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_null_first_row_does_not_hide_bounds(self) -> None:
        (col,) = profile_csv('v\n""\n5\n2\n')["columns"]
        self.assertEqual(col["null_count"], 1)
        self.assertEqual(col["min"], 2)
        self.assertEqual(col["max"], 5)

    def test_ragged_and_drift_on_different_lines_both_reported(self) -> None:
        text = "a,b\n1,2\n3\n4,5\n6,7\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3, None)])
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][0]["null_count"], 0)

    def test_duplicate_header_in_header_only_file(self) -> None:
        report = profile_csv("p,p\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1, "p")])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["column_count"], 2)

    def test_iso_date_at_string_drift_boundary(self) -> None:
        (col,) = profile_csv("d\n2024-01-01\n2024-01-02\n2024-13-01\n")["columns"]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual(col["max"], "2024-01-02")

    def test_anomalies_sorted_by_line(self) -> None:
        text = "a,b\n1\nx,2\n3,4,5\n"
        report = profile_csv(text)
        lines = [a["line"] for a in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
