import json
import unittest

from repo_ready.csv_profiler_d24e1_284 import profile_csv


def _column(report, name):
    return next(c for c in report["columns"] if c["name"] == name)


def _kinds(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_are_inferred(self) -> None:
        text = "i,f,b,d,s\n1,1.5,true,2024-01-02,alpha\n2,2,false,2024-02-03,beta\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "i")["type"], "int")
        self.assertEqual(_column(report, "f")["type"], "float")
        self.assertEqual(_column(report, "b")["type"], "bool")
        self.assertEqual(_column(report, "d")["type"], "iso_date")
        self.assertEqual(_column(report, "s")["type"], "string")

    def test_int_and_float_mix_is_float(self) -> None:
        report = profile_csv("n\n1\n2.5\n")
        column = _column(report, "n")
        self.assertEqual(column["type"], "float")
        self.assertEqual(column["min"], 1.0)
        self.assertEqual(column["max"], 2.5)

    def test_bounds_and_distinct_counts(self) -> None:
        report = profile_csv("n,s\n3,pear\n-2,apple\n3,zebra\n")
        number = _column(report, "n")
        self.assertEqual((number["min"], number["max"]), (-2, 3))
        self.assertEqual(number["distinct_count"], 2)
        text = _column(report, "s")
        self.assertEqual((text["min"], text["max"]), ("apple", "zebra"))
        self.assertEqual(text["distinct_count"], 3)

    def test_iso_dates_and_invalid_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-01-01\n")
        column = _column(report, "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-01-01", "2024-02-29"))

    def test_impossible_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n")
        self.assertEqual(_column(report, "d")["type"], "string")

    def test_bool_is_case_insensitive_and_bounds_are_none(self) -> None:
        report = profile_csv("b\nTRUE\nfalse\n")
        column = _column(report, "b")
        self.assertEqual(column["type"], "bool")
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])

    def test_numeric_lookalikes_stay_string(self) -> None:
        report = profile_csv("v\nnan\ninf\n1_000\n")
        self.assertEqual(_column(report, "v")["type"], "string")

    def test_leading_zero_and_signed_ints(self) -> None:
        report = profile_csv("v\n007\n+3\n")
        column = _column(report, "v")
        self.assertEqual(column["type"], "int")
        self.assertEqual((column["min"], column["max"]), (3, 7))


class TestNullsAndAnomalies(unittest.TestCase):
    def test_null_rate_and_count(self) -> None:
        report = profile_csv("a,b\n1,\n2,x\n,\n4,\n")
        a = _column(report, "a")
        b = _column(report, "b")
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["distinct_count"], 1)

    def test_high_null_column_reported_without_line(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.5)
        high = _kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertIsNone(high[0]["line"])

    def test_high_null_threshold_is_strict(self) -> None:
        report = profile_csv("a\n1\n\n", high_null_threshold=0.5)
        self.assertEqual(_kinds(report, "high_null"), [])

    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)

    def test_ragged_short_row_counts_missing_cells_as_null(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n")
        self.assertEqual(_column(report, "b")["null_count"], 1)

    def test_duplicate_headers_reported_on_header_line(self) -> None:
        report = profile_csv("x,y,x,x\n1,2,3,4\n")
        dups = _kinds(report, "duplicate_header")
        self.assertEqual(
            dups,
            [
                {"kind": "duplicate_header", "line": 1, "column": "x"},
                {"kind": "duplicate_header", "line": 1, "column": "x"},
            ],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x", "x"])

    def test_type_drift_reports_line_expected_and_value(self) -> None:
        text = "id,amount\n1,10\n2,20\n3,oops\n4,40\n"
        report = profile_csv(text)
        drift = _kinds(report, "type_drift")
        self.assertEqual(
            drift,
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": "amount",
                    "expected": "int",
                    "value": "oops",
                }
            ],
        )
        self.assertEqual(_column(report, "amount")["type"], "string")

    def test_type_drift_with_blank_lines_uses_physical_line(self) -> None:
        report = profile_csv("n\n1\n\n2\nzz\n")
        drift = _kinds(report, "type_drift")
        self.assertEqual([d["line"] for d in drift], [5])

    def test_quoted_multiline_record_starts_on_its_first_line(self) -> None:
        report = profile_csv('n,note\n1,"a\nb"\n2,c\nx,d\n')
        drift = _kinds(report, "type_drift")
        self.assertEqual([d["line"] for d in drift], [5])

    def test_no_drift_in_text_column(self) -> None:
        report = profile_csv("s\nabc\n12\nxyz\n")
        self.assertEqual(_kinds(report, "type_drift"), [])

    def test_anomalies_are_sorted_by_line(self) -> None:
        report = profile_csv("a,a\n1,2,3\n")
        lines = [a["line"] for a in report["anomalies"] if a["line"] is not None]
        self.assertEqual(lines, sorted(lines))


class TestEmptyInputsAndDialect(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["anomalies"], [])

    def test_blank_lines_only(self) -> None:
        report = profile_csv("\n\n\n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(len(report["columns"]), 2)
        column = _column(report, "a")
        self.assertEqual(column["null_rate"], 0.0)
        self.assertEqual(column["distinct_count"], 0)
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])

    def test_blank_lines_between_rows_are_skipped(self) -> None:
        report = profile_csv("a\n1\n\n2\n")
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(_column(report, "a")["distinct_count"], 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n", delimiter=";")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(len(report["columns"]), 2)

    def test_sniffed_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n3|4\n")
        self.assertEqual(report["dialect"], {"delimiter": "|"})

    def test_default_delimiter_is_comma_when_sniff_fails(self) -> None:
        report = profile_csv("solo\n1\n")
        self.assertEqual(report["dialect"], {"delimiter": ","})

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter="")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=-0.1)
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=True)


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "z,a,m\n1,x,2024-01-01\n,y,bad\n3,,2024-01-03\n4,4,5,6\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        encoded = json.dumps(first, sort_keys=True)
        self.assertEqual(json.loads(encoded), first)
        self.assertEqual([c["name"] for c in first["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
