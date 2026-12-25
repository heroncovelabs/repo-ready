import json
import unittest

from repo_ready.csv_profiler_d25o5_078 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestMixedTypes(unittest.TestCase):
    def test_infers_types_bounds_and_nulls(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,1.5,true,2024-01-02,alice\n"
            "2,2.25,false,2024-02-03,bob\n"
        )
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 2))
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (1.5, 2.25))
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertIsNone(column(report, "active")["min"])
        self.assertEqual(column(report, "joined")["type"], "iso_date")
        self.assertEqual(column(report, "joined")["min"], "2024-01-02")
        self.assertEqual(column(report, "joined")["max"], "2024-02-03")
        self.assertEqual(column(report, "name")["type"], "string")
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_null_rate_and_distinct_count(self) -> None:
        text = "a,b\n,1\n,1\n3,\n"
        report = profile_csv(text, delimiter=",")
        a = column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (2, 0.6667, 1))
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (1, 0.3333, 1))
        self.assertEqual(b["type"], "int")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "x,y\n1,a\n2,b\n"
        first = profile_csv(text, delimiter=",")
        second = profile_csv(text, delimiter=",")
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_semicolon_delimiter_is_sniffed(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "b")["max"], 6)


class TestRaggedRows(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n4,5,6\n", delimiter=",")
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "detail": "expected 2 fields, got 1"},
                {"kind": "ragged_row", "line": 4, "detail": "expected 2 fields, got 3"},
            ],
        )
        self.assertEqual(column(report, "a")["null_count"], 0)

    def test_ragged_rows_are_excluded_from_column_stats(self) -> None:
        report = profile_csv("a\n1\n9,9\n2\n", delimiter=",")
        self.assertEqual(column(report, "a")["max"], 2)
        self.assertEqual(column(report, "a")["null_count"], 0)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_is_reported_on_header_line(self) -> None:
        report = profile_csv("a,b,a\n1,2,3\n", delimiter=",")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "detail": "column 'a' at position 3 repeats position 1",
                }
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b", "a"])

    def test_header_line_is_offset_by_leading_blank_lines(self) -> None:
        report = profile_csv("\nx,x\n1,2\n", delimiter=",")
        self.assertEqual(report["anomalies"][0]["line"], 2)


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_column_is_flagged(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n3,\n", delimiter=",")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "high_null_column",
                    "line": None,
                    "detail": "column 'a' null rate 0.6667 >= 0.5",
                }
            ],
        )

    def test_type_drift_reports_exact_line(self) -> None:
        values = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "x"]
        text = "n\n" + "\n".join(values) + "\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "type_drift", "line": 11, "detail": "column 'n' expected int, got 'x'"}],
        )

    def test_drift_below_threshold_makes_column_string(self) -> None:
        text = "n\n1\nx\ny\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(column(report, "n")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_anomalies_sorted_by_line(self) -> None:
        report = profile_csv("a,b\n1\n2,3,4\n", delimiter=",")
        lines = [a["line"] for a in report["anomalies"]]
        self.assertEqual(lines, [2, 3])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_column(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-12-31\n", delimiter=",")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(column(report, "d")["min"], "2023-12-31")

    def test_impossible_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-29\n2023-01-01\n", delimiter=",")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_wrong_shape_is_not_a_date(self) -> None:
        report = profile_csv("d\n2024/01/02\n2024-1-2\n", delimiter=",")
        self.assertEqual(column(report, "d")["type"], "string")


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(
            profile_csv(""),
            {"dialect": {"delimiter": ",", "quotechar": '"'}, "columns": [], "anomalies": []},
        )

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n\n", delimiter=",")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n", delimiter=",")
        a = column(report, "a")
        self.assertEqual(
            (a["type"], a["null_count"], a["null_rate"], a["distinct_count"], a["min"], a["max"]),
            ("string", 0, 0.0, 0, None, None),
        )
        self.assertEqual(report["anomalies"], [])


class TestValidation(unittest.TestCase):
    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv(b"a,b\n")  # type: ignore[arg-type]

    def test_bad_delimiter_raises(self) -> None:
        for bad in ("", ",,", 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a,b\n", delimiter=bad)  # type: ignore[arg-type]

    def test_bad_quotechar_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a,b\n", quotechar="")

    def test_bad_threshold_raises(self) -> None:
        for bad in (-0.1, 1.5, True, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a,b\n", delimiter=",", high_null_threshold=bad)  # type: ignore[arg-type]

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv('a\n"x\n', delimiter=",")


if __name__ == "__main__":
    unittest.main()
