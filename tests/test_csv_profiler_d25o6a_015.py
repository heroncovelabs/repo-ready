import json
import unittest

from repo_ready.csv_profiler_d25o6a_015 import HIGH_NULL_RATE, TYPES, profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[str, int]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,created,name\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.25,false,2023-12-31,beta\n"
            "3,,TRUE,2024-06-01,alpha\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "created", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (1.5, 2.25))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 1 / 3)
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "created")["type"], "iso_date")
        self.assertEqual(
            (column(report, "created")["min"], column(report, "created")["max"]),
            ("2023-12-31", "2024-06-01"),
        )
        name = column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertIsNone(name["min"])
        self.assertIsNone(name["max"])
        self.assertEqual(report["anomalies"], [])

    def test_int_column_with_float_value_is_float(self) -> None:
        report = profile_csv("x\n1.5\n2.5\n3\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual((column(report, "x")["min"], column(report, "x")["max"]), (1.5, 3.0))
        self.assertEqual(report["anomalies"], [])

    def test_iso_date_column_bounds_and_nulls(self) -> None:
        report = profile_csv("when,n\n2024-03-01,1\n,2\n2023-11-30,3\n2024-03-01,4\n")
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-11-30", "2024-03-01"))
        self.assertEqual(when["null_count"], 1)
        self.assertEqual(when["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-01-01\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", 2)])

    def test_all_null_column_is_empty(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = column(report, "b")
        self.assertEqual(b["type"], "empty")
        self.assertEqual(b["null_rate"], 1.0)
        self.assertEqual(b["distinct_count"], 0)
        self.assertIsNone(b["min"])

    def test_types_constant(self) -> None:
        self.assertEqual(TYPES, ("int", "float", "bool", "iso_date", "string"))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3), ("ragged_row", 4)])
        self.assertEqual(report["anomalies"][0]["detail"], "expected 3 fields, found 2")
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "a")["distinct_count"], 2)

    def test_duplicate_headers_reported_on_header_line(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1)])
        self.assertIn("'id'", report["anomalies"][0]["detail"])

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n4,\n"
        report = profile_csv(text)
        self.assertEqual(HIGH_NULL_RATE, 0.5)
        self.assertEqual(kinds(report), [("high_null_column", 1)])
        self.assertEqual(column(report, "b")["null_count"], 3)
        self.assertEqual(column(report, "b")["null_rate"], 0.75)

    def test_null_rate_exactly_at_threshold_is_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n")
        self.assertEqual(column(report, "b")["null_rate"], 0.5)
        self.assertEqual(kinds(report), [("high_null_column", 1)])

    def test_type_drift_with_exact_line(self) -> None:
        text = "n\n1\n2\nthree\n4\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(kinds(report), [("type_drift", 4)])
        self.assertEqual(column(report, "n")["max"], 4)

    def test_type_drift_on_iso_date_column(self) -> None:
        report = profile_csv("d\n2024-01-01\nlater\n2024-03-03\n")
        self.assertEqual(kinds(report), [("type_drift", 3)])

    def test_quoted_multiline_record_keeps_physical_lines(self) -> None:
        text = 'a,b\n"x\ny",1\n2,2\n3,3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(kinds(report), [("type_drift", 2)])
        self.assertEqual(column(report, "b")["type"], "int")

    def test_blank_line_counts_toward_line_numbers(self) -> None:
        report = profile_csv("a,b\n1,2\n\n3\n")
        self.assertEqual(kinds(report), [("ragged_row", 4)])

    def test_semicolon_dialect(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n5;6\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(report["row_count"], 3)

    def test_crlf_terminator_detected(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n")
        self.assertEqual(report["dialect"]["lineterminator"], "\r\n")


class TestEmptyAndErrors(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "empty")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_non_string_input_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n1,2\n")  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_json_serializable_and_stable(self) -> None:
        text = "z,a\n1,2024-01-01\n,x\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([c["name"] for c in profile_csv(text)["columns"]], ["z", "a"])


if __name__ == "__main__":
    unittest.main()
