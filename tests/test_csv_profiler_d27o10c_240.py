import json
import unittest

from repo_ready.csv_profiler_d27o10c_240 import profile_csv


def anomaly_keys(report: dict) -> list[tuple[str, int, str | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestMixedTypes(unittest.TestCase):
    TEXT = (
        "id,name,score,active,joined\n"
        "1,ann,1.5,true,2024-01-02\n"
        "2,bob,2,false,2024-02-10\n"
        "3,,3.25,TRUE,2023-12-31\n"
    )

    def test_column_types_and_order(self) -> None:
        report = profile_csv(self.TEXT)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "score", "active", "joined"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "string", "float", "bool", "iso_date"],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_numeric_bounds(self) -> None:
        columns = {c["name"]: c for c in profile_csv(self.TEXT)["columns"]}
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["score"]["min"], columns["score"]["max"]), (1.5, 3.25))

    def test_iso_date_bounds_are_iso_strings(self) -> None:
        joined = profile_csv(self.TEXT)["columns"][4]
        self.assertEqual(joined["min"], "2023-12-31")
        self.assertEqual(joined["max"], "2024-02-10")

    def test_bool_bounds_and_distinct(self) -> None:
        active = profile_csv(self.TEXT)["columns"][3]
        self.assertEqual((active["min"], active["max"]), ("false", "true"))
        self.assertEqual(active["distinct_count"], 3)

    def test_null_rate_and_distinct(self) -> None:
        name = profile_csv(self.TEXT)["columns"][1]
        self.assertEqual(name["null_count"], 1)
        self.assertEqual(name["null_rate"], 0.333333)
        self.assertEqual(name["distinct_count"], 2)
        self.assertIsNone(name["min"])
        self.assertIsNone(name["max"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = profile_csv(self.TEXT)
        second = profile_csv(self.TEXT)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)


class TestDialect(unittest.TestCase):
    def test_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_default_delimiter_is_comma(self) -> None:
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_quoted_field_with_delimiter(self) -> None:
        report = profile_csv('a,b\n"x,y",1\n')
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["anomalies"], [])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_reported_with_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(
            anomaly_keys(report),
            [("ragged_row", 3, None), ("ragged_row", 4, None)],
        )
        self.assertEqual(report["anomalies"][0]["detail"], "expected 3 fields, found 2")
        self.assertEqual(report["anomalies"][1]["detail"], "expected 3 fields, found 4")
        self.assertEqual(report["row_count"], 3)

    def test_short_row_is_padded_with_empty(self) -> None:
        columns = profile_csv("a,b,c\n1,2,3\n4,5\n")["columns"]
        self.assertEqual(columns[2]["null_count"], 1)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_header_line(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(anomaly_keys(report), [("duplicate_header", 1, "x")])
        self.assertEqual(report["anomalies"][0]["detail"], "header 'x' repeats column 1")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])

    def test_header_names_are_stripped_before_comparison(self) -> None:
        report = profile_csv("x, x \n1,2\n")
        self.assertEqual(anomaly_keys(report), [("duplicate_header", 1, "x")])


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,4\n")
        self.assertEqual(anomaly_keys(report), [("high_null_column", 1, "b")])
        b = report["columns"][1]
        self.assertEqual(b["null_rate"], 0.666667)
        self.assertEqual((b["min"], b["max"]), (4, 4))

    def test_type_drift_with_exact_line(self) -> None:
        report = profile_csv("n\n1\n2\nx\n4\n5\n")
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(anomaly_keys(report), [("type_drift", 4, "n")])
        self.assertEqual(report["anomalies"][0]["detail"], "'x' is not int")

    def test_no_drift_when_values_are_mostly_wrong(self) -> None:
        report = profile_csv("s\n1\nx\ny\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])


class TestIsoDates(unittest.TestCase):
    def test_valid_iso_dates_are_iso_date(self) -> None:
        column = profile_csv("d\n2024-01-01\n2024-02-29\n")["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-02-29"))

    def test_impossible_date_is_not_iso_date(self) -> None:
        column = profile_csv("d\n2024-01-01\n2024-02-30\n")["columns"][0]
        self.assertEqual(column["type"], "string")

    def test_non_iso_format_is_not_iso_date(self) -> None:
        column = profile_csv("d\n01/02/2024\n01/03/2024\n")["columns"][0]
        self.assertEqual(column["type"], "string")


class TestEmptyInput(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["type"], "empty")
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["row_count"], 0)


class TestValidation(unittest.TestCase):
    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]

    def test_high_null_rate_out_of_range_raises(self) -> None:
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_rate=bad)

    def test_high_null_rate_must_be_number(self) -> None:
        for bad in ("0.5", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                profile_csv("a\n1\n", high_null_rate=bad)  # type: ignore[arg-type]


class TestEdgeLineNumbers(unittest.TestCase):
    def test_blank_line_keeps_physical_line_numbers(self) -> None:
        # Lines: 1 header, 2 "1", 3 blank, 4 "2", 5 "x" (drift), 6-8 numbers.
        report = profile_csv("a\n1\n\n2\nx\n3\n4\n5\n")
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["row_count"], 6)
        self.assertEqual(anomaly_keys(report), [("type_drift", 5, "a")])

    def test_all_empty_column_is_high_null(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = report["columns"][1]
        self.assertEqual(b["type"], "empty")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(anomaly_keys(report), [("high_null_column", 1, "b")])


if __name__ == "__main__":
    unittest.main()
