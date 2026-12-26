import json
import unittest

from repo_ready.csv_profiler_d26o8a_039 import profile_csv, to_json

MIXED = (
    "id,name,score,active,joined\n"
    "1,ann,2.5,true,2024-01-03\n"
    "2,bob,3,false,2024-02-10\n"
    "3,,4.25,true,\n"
)


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[int, str]]:
    return [(a["line"], a["kind"]) for a in report["anomalies"]]


class TestMixedTypes(unittest.TestCase):
    def setUp(self) -> None:
        self.report = profile_csv(MIXED)

    def test_column_order_and_rows(self) -> None:
        self.assertEqual([c["name"] for c in self.report["columns"]], ["id", "name", "score", "active", "joined"])
        self.assertEqual([c["index"] for c in self.report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(self.report["rows"], 3)
        self.assertEqual(self.report["header_line"], 1)

    def test_int_column(self) -> None:
        self.assertEqual(
            column(self.report, "id"),
            {"name": "id", "index": 0, "type": "int", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 3, "min": 1, "max": 3},
        )

    def test_string_column_with_null(self) -> None:
        c = column(self.report, "name")
        self.assertEqual(c["type"], "string")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["null_rate"], 0.333333)
        self.assertEqual(c["distinct_count"], 2)
        self.assertEqual((c["min"], c["max"]), ("ann", "bob"))

    def test_float_column_accepts_ints(self) -> None:
        c = column(self.report, "score")
        self.assertEqual(c["type"], "float")
        self.assertEqual((c["min"], c["max"]), (2.5, 4.25))

    def test_bool_column(self) -> None:
        c = column(self.report, "active")
        self.assertEqual(c["type"], "bool")
        self.assertEqual((c["min"], c["max"]), (False, True))
        self.assertEqual(c["distinct_count"], 2)

    def test_iso_date_column_with_null(self) -> None:
        c = column(self.report, "joined")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual((c["min"], c["max"]), ("2024-01-03", "2024-02-10"))

    def test_no_anomalies_for_clean_input(self) -> None:
        self.assertEqual(self.report["anomalies"], [])

    def test_dialect_detection(self) -> None:
        self.assertEqual(self.report["dialect"], {"delimiter": ",", "quotechar": '"'})
        semi = profile_csv("a;b\n1;2\n")
        self.assertEqual(semi["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")


class TestIsoDates(unittest.TestCase):
    def test_invalid_calendar_date_is_drift(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n2024-01-02\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(kinds(report), [(2, "type_drift")])

    def test_invalid_calendar_date_alone_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_valid_leap_day_is_iso_date(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n")
        c = column(report, "d")
        self.assertEqual(c["type"], "iso_date")
        self.assertEqual((c["min"], c["max"]), ("2023-12-31", "2024-02-29"))


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_flagged_with_lines(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        self.assertEqual(kinds(report), [(3, "ragged_row"), (4, "ragged_row")])
        self.assertEqual(report["anomalies"][0]["detail"], "expected 3 fields, got 2")
        self.assertEqual(report["anomalies"][1]["detail"], "expected 3 fields, got 4")

    def test_missing_cell_is_null_and_extra_cell_ignored(self) -> None:
        c = column(profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n"), "c")
        self.assertEqual(c["null_count"], 1)
        self.assertEqual(c["distinct_count"], 2)
        self.assertEqual((c["min"], c["max"]), (3, 8))


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reported_on_header_line(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(kinds(report), [(1, "duplicate_header")])
        self.assertEqual(report["anomalies"][0]["detail"], "column 2 repeats header name 'id'")
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_column_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(kinds(report), [(1, "high_null_column")])
        self.assertEqual(column(report, "b")["null_rate"], 0.666667)

    def test_threshold_is_configurable(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.7)
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_reports_exact_line(self) -> None:
        report = profile_csv("n\n1\n2\nthree\n4\n")
        self.assertEqual(kinds(report), [(4, "type_drift")])
        self.assertEqual(report["anomalies"][0]["detail"], "column 'n' expects int, got 'three'")
        self.assertEqual(column(report, "n")["type"], "int")

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        report = profile_csv("a\n\n1\nx\n")
        self.assertEqual(report["rows"], 2)
        self.assertEqual(kinds(report), [(4, "type_drift")])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["rows"], 0)
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["header_line"], 0)

    def test_header_only_gives_empty_columns(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["rows"], 0)
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual((column(report, "a")["min"], column(report, "a")["max"]), (None, None))

    def test_all_null_column_is_empty(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n")
        self.assertEqual(column(report, "b")["type"], "empty")
        self.assertEqual(column(report, "b")["null_count"], 2)


class TestValidationAndJson(unittest.TestCase):
    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(5)  # type: ignore[arg-type]

    def test_rejects_bad_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(TypeError):
            profile_csv("a\n1\n", high_null_threshold=True)  # type: ignore[arg-type]

    def test_report_is_json_round_trip_and_deterministic(self) -> None:
        report = profile_csv(MIXED)
        self.assertEqual(json.loads(to_json(report)), report)
        self.assertEqual(to_json(report), to_json(profile_csv(MIXED)))


if __name__ == "__main__":
    unittest.main()
