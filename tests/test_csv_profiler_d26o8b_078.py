import json
import unittest

from repo_ready.csv_profiler_d26o8b_078 import profile_csv, sniff_dialect


def column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report):
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestSniffDialect(unittest.TestCase):
    def test_comma_default(self) -> None:
        d = sniff_dialect("a,b\n1,2\n")
        self.assertEqual(d["delimiter"], ",")
        self.assertEqual(d["quotechar"], '"')
        self.assertEqual(d["lineterminator"], "\n")

    def test_semicolon_and_crlf(self) -> None:
        d = sniff_dialect("a;b\r\n1;2\r\n3;4\r\n")
        self.assertEqual(d["delimiter"], ";")
        self.assertEqual(d["lineterminator"], "\r\n")

    def test_fallback_on_empty(self) -> None:
        self.assertEqual(sniff_dialect("")["delimiter"], ",")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ValueError):
            sniff_dialect(None)  # type: ignore[arg-type]


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,name,when\n"
            "1,2.5,true,apple,2024-01-02\n"
            "2,3,no,banana,2024-03-04\n"
            "3,,yes,cherry,2023-12-31\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "name", "when"])
        self.assertEqual(column(report, "id"), {
            "name": "id", "type": "int", "null_count": 0, "null_rate": 0.0,
            "distinct_count": 3, "min": 1, "max": 3,
        })
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.3333)
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertIsNone(column(report, "active")["min"])
        self.assertEqual(column(report, "name")["type"], "string")
        self.assertEqual((column(report, "name")["min"], column(report, "name")["max"]), ("apple", "cherry"))
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-12-31", "2024-03-04"))
        self.assertEqual(report["anomalies"], [])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))

    def test_ragged_rows_reported_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "expected 3 fields, got 2")
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_blank_lines_count_for_line_numbers(self) -> None:
        text = "a,b\n\n1,2\n3\n"
        report = profile_csv(text)
        # column b has 1 null of 2 rows (null rate 0.5 >= HIGH_NULL_RATE)
        self.assertEqual(kinds(report), [("high_null_rate", 1), ("ragged_row", 4)])

    def test_duplicate_headers(self) -> None:
        text = "id,name,id\n1,a,2\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        self.assertIn("column 3 repeats header 'id' from column 1", report["anomalies"][0]["detail"])
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id"])

    def test_type_drift_in_int_column_with_exact_line(self) -> None:
        text = "n\n1\n2\nthree\n4\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "column 'n' expected int, got 'three'")
        self.assertEqual((column(report, "n")["min"], column(report, "n")["max"]), (1, 4))

    def test_float_column_accepts_ints(self) -> None:
        report = profile_csv("x\n1\n2.5\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(report["anomalies"], [])

    def test_string_majority_has_no_drift(self) -> None:
        report = profile_csv("n\n1\nab\ncd\n")
        self.assertEqual(column(report, "n")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_iso_date_drift_detected(self) -> None:
        text = "d\n2024-01-01\n2024-01-02\n2024-02-30x\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual((column(report, "d")["min"], column(report, "d")["max"]), ("2024-01-01", "2024-01-02"))

    def test_high_null_rate_flagged_on_header_line(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "b")["null_count"], 2)
        self.assertIn(("high_null_rate", 1), kinds(report))

    def test_null_tokens_are_not_values(self) -> None:
        text = "a\nNA\nnull\n5\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["type"], "int")
        self.assertEqual(column(report, "a")["null_count"], 2)

    def test_header_only_is_empty_type(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_empty_input_raises(self) -> None:
        for bad in ("", "   \n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_quoted_field_with_delimiter(self) -> None:
        text = 'name,city\n"Doe, J","New ""York"""\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(column(report, "name")["max"], "Doe, J")
        self.assertEqual(report["anomalies"], [])


if __name__ == "__main__":
    unittest.main()
