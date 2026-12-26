import json
import unittest

from repo_ready.csv_profiler_d26o7a_027 import profile_csv_text


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[str, int]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestMixedTypes(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,signed_on,name\n"
            "1,2.5,true,2024-01-02,alpha\n"
            "2,3.0,false,2024-03-04,beta\n"
            "3,10,true,2023-12-31,gamma\n"
        )
        report = profile_csv_text(text)
        self.assertEqual(report["header"], ["id", "price", "active", "signed_on", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (2.5, 10.0))
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertIsNone(column(report, "active")["min"])
        self.assertEqual(column(report, "signed_on")["type"], "iso_date")
        self.assertEqual(
            (column(report, "signed_on")["min"], column(report, "signed_on")["max"]),
            ("2023-12-31", "2024-03-04"),
        )
        self.assertEqual(column(report, "name")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_null_rate_and_distinct_count(self) -> None:
        text = "a,b\n1,x\n,x\n  ,y\n2,\n"
        report = profile_csv_text(text)
        a = column(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual(a["type"], "int")
        b = column(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["null_rate"], 0.25)
        self.assertEqual(b["distinct_count"], 2)
        self.assertEqual(b["type"], "string")

    def test_all_empty_column_is_typed_empty(self) -> None:
        report = profile_csv_text("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual(b["type"], "empty")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(b["distinct_count"], 0)
        self.assertIsNone(b["min"])
        self.assertIsNone(b["max"])

    def test_columns_keep_header_order(self) -> None:
        report = profile_csv_text("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_report_is_json_serialisable_and_deterministic(self) -> None:
        text = "a,b\n1,2024-01-01\n2,2024-01-02\n"
        first = json.dumps(profile_csv_text(text), sort_keys=True)
        second = json.dumps(profile_csv_text(text), sort_keys=True)
        self.assertEqual(first, second)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv_text(text)
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertIsNone(report["anomalies"][0]["column"])
        self.assertIn("2 fields", report["anomalies"][0]["detail"])

    def test_duplicate_headers_reported_at_header_line(self) -> None:
        report = profile_csv_text("id,name,id\n1,a,2\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        self.assertEqual(report["anomalies"][0]["column"], "id")

    def test_high_null_column_flagged_at_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n4,\n"
        report = profile_csv_text(text)
        self.assertEqual(kinds(report), [("high_null_column", 1)])
        self.assertEqual(report["anomalies"][0]["column"], "b")
        lower = profile_csv_text(text, high_null_threshold=0.75)
        self.assertEqual(kinds(lower), [("high_null_column", 1)])
        higher = profile_csv_text(text, high_null_threshold=0.8)
        self.assertEqual(kinds(higher), [])

    def test_type_drift_reports_exact_line(self) -> None:
        text = "n,v\n1,a\n2,b\nthree,c\n4,d\n5,e\n"
        report = profile_csv_text(text)
        self.assertEqual(column(report, "n")["type"], "string")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual(report["anomalies"][0]["column"], "n")

    def test_no_drift_when_no_dominant_majority(self) -> None:
        # int accepts 1 of 4 values and bool accepts 1 of 4 ("1"), so neither
        # is a strict majority and no value is reported as drift.
        report = profile_csv_text("n\n1\nx\nq\nz\n")
        self.assertEqual(kinds(report), [])

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        report = profile_csv_text("a,b\n\n1,2\n3\n", high_null_threshold=1)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(kinds(report), [("ragged_row", 4)])

    def test_quoted_multiline_field_keeps_start_line(self) -> None:
        report = profile_csv_text('a,b\n"x\ny",1\n2\n', high_null_threshold=1)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(kinds(report), [("ragged_row", 4)])


class TestDialect(unittest.TestCase):
    def test_semicolon_delimiter_detected(self) -> None:
        report = profile_csv_text("a;b;c\n1;2;3\n4;5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b", "c"])

    def test_tab_delimiter_and_line_terminator(self) -> None:
        report = profile_csv_text("a\tb\r\n1\t2\r\n")
        self.assertEqual(report["dialect"]["delimiter"], "\t")
        self.assertEqual(report["dialect"]["line_terminator"], "CRLF")
        self.assertEqual(report["dialect"]["quotechar"], '"')

    def test_default_delimiter_is_comma(self) -> None:
        self.assertEqual(profile_csv_text("a,b\n1,2\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv_text("solo\n1\n")["dialect"]["line_terminator"], "LF")


class TestDuplicateAndHeaderEdges(unittest.TestCase):
    def test_header_names_are_stripped(self) -> None:
        report = profile_csv_text(" a , b \n1,2\n")
        self.assertEqual(report["header"], ["a", "b"])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv_text("")
        self.assertEqual(
            report,
            {
                "dialect": {"delimiter": ",", "quotechar": '"', "line_terminator": "none"},
                "header": [],
                "row_count": 0,
                "columns": [],
                "anomalies": [],
            },
        )

    def test_blank_lines_only(self) -> None:
        report = profile_csv_text("\n\n   \n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])

    def test_header_only(self) -> None:
        report = profile_csv_text("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["empty", "empty"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])


class TestValidation(unittest.TestCase):
    def test_text_must_be_string(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv_text(b"a,b\n")  # type: ignore[arg-type]

    def test_threshold_must_be_number_in_unit_range(self) -> None:
        for bad in (-0.1, 1.5, True, "0.5", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv_text("a\n1\n", high_null_threshold=bad)  # type: ignore[arg-type]

    def test_threshold_boundaries_accepted(self) -> None:
        profile_csv_text("a\n1\n", high_null_threshold=0)
        profile_csv_text("a\n1\n", high_null_threshold=1)


class TestIsoDatesAndDrift(unittest.TestCase):
    def test_invalid_calendar_date_makes_column_string(self) -> None:
        # 2024-02-30 has the ISO shape but is not a real day, so it is not iso_date.
        report = profile_csv_text("d\n2024-01-01\n2024-02-30\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_iso_date_shape_is_strict(self) -> None:
        report = profile_csv_text("d\n2024-1-01\n2024-01-02\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_int_column_drift_reports_exact_line(self) -> None:
        report = profile_csv_text("n\n10\n20\nabc\n30\n40\n")
        self.assertEqual(column(report, "n")["type"], "string")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertIn("'abc'", report["anomalies"][0]["detail"])

    def test_iso_date_column_drift_reports_exact_line(self) -> None:
        report = profile_csv_text("d\n2024-01-01\n2024-01-02\nnot-a-date\n2024-01-04\n")
        self.assertEqual(kinds(report), [("type_drift", 4)])

    def test_float_column_drift_reports_exact_line(self) -> None:
        report = profile_csv_text("f\n1.5\n2\n3.25\nxyz\n")
        self.assertEqual(kinds(report), [("type_drift", 5)])


if __name__ == "__main__":
    unittest.main()
