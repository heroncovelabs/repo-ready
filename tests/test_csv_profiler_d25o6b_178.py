import json
import unittest

from repo_ready.csv_profiler_d25o6b_178 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def anomalies_of(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,price,active,signed_on,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2,False,2024-03-04,beta\n"
            "3,,true,,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "signed_on")["type"], "iso_date")
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual(report["row_count"], 3)

    def test_bounds_and_distinct_counts(self) -> None:
        text = "n,f,d,s\n5,-1.5,2024-02-01,pear\n-2,2.25,2023-12-31,apple\n5,,,pear\n"
        report = profile_csv(text)
        n = column(report, "n")
        self.assertEqual((n["min"], n["max"], n["distinct_count"]), (-2, 5, 2))
        f = column(report, "f")
        self.assertEqual((f["type"], f["min"], f["max"]), ("float", -1.5, 2.25))
        d = column(report, "d")
        self.assertEqual((d["min"], d["max"]), ("2023-12-31", "2024-02-01"))
        s = column(report, "s")
        self.assertEqual((s["type"], s["min"], s["max"], s["distinct_count"]), ("string", "apple", "pear", 2))

    def test_bool_has_no_bounds(self) -> None:
        report = profile_csv("flag\ntrue\nFALSE\n")
        flag = column(report, "flag")
        self.assertEqual(flag["type"], "bool")
        self.assertIsNone(flag["min"])
        self.assertIsNone(flag["max"])

    def test_iso_date_requires_real_calendar_date(self) -> None:
        # 2024-02-30 is not a calendar date, so it is drift on line 2;
        # the column is iso_date because 2024-02-29 fits.
        report = profile_csv("d\n2024-02-30\n2024-02-29\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(
            [(a["line"], a["column"]) for a in anomalies_of(report, "type_drift")],
            [(2, "d")],
        )
        self.assertEqual(column(report, "d")["max"], "2024-02-29")

    def test_null_rate_and_counts(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n,x\n,\n")
        a = column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"]), (2, 0.5))
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["type"], "string")
        self.assertEqual(b["min"], "x")
        self.assertEqual(b["max"], "x")

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv("zeta,alpha,mid\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["zeta", "alpha", "mid"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])


class TestDialect(unittest.TestCase):
    def test_semicolon_and_tab_delimiters(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_default_delimiter_and_terminator(self) -> None:
        dialect = profile_csv("a,b\r\n1,2\r\n")["dialect"]
        self.assertEqual(dialect, {"delimiter": ",", "quotechar": '"', "line_terminator": "\\r\\n"})
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["line_terminator"], "\\n")
        self.assertEqual(profile_csv("a")["dialect"]["line_terminator"], "none")

    def test_quoted_delimiter_is_one_value(self) -> None:
        report = profile_csv('name,note\n"Smith, J",ok\n')
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(anomalies_of(report, "ragged_row"), [])
        self.assertEqual(column(report, "name")["distinct_count"], 1)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_have_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [3, 4])
        self.assertEqual(ragged[0]["detail"], "row has 2 fields, header has 3")
        self.assertEqual(ragged[1]["detail"], "row has 4 fields, header has 3")

    def test_blank_lines_are_skipped_but_counted_in_line_numbers(self) -> None:
        report = profile_csv("a,b\n\n1\n")
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [3])
        self.assertEqual(report["row_count"], 1)

    def test_multiline_quoted_record_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in anomalies_of(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        dups = anomalies_of(report, "duplicate_header")
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0]["line"], 1)
        self.assertEqual(dups[0]["column"], "id")
        self.assertEqual(dups[0]["detail"], "header 'id' appears 2 times")

    def test_high_null_column_default_and_custom_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        high = anomalies_of(report, "high_null_column")
        self.assertEqual([(a["line"], a["column"]) for a in high], [(1, "b")])
        self.assertEqual(anomalies_of(profile_csv(text, high_null_threshold=0.7), "high_null_column"), [])
        # Column b has 2 of 3 nulls (0.666667 > 0.0); column a has none.
        zero = anomalies_of(profile_csv(text, high_null_threshold=0.0), "high_null_column")
        self.assertEqual([a["column"] for a in zero], ["b"])

    def test_type_drift_reports_exact_line(self) -> None:
        # Column n is int-dominant (3 of 4); "x" on line 4 drifts.
        text = "n,d\n1,2024-01-01\n2,2024-01-02\nx,2024-01-03\n4,soon\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "n")["max"], 4)
        self.assertEqual(column(report, "d")["type"], "iso_date")
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, "n"), (5, "d")])

    def test_mixed_column_without_majority_is_string(self) -> None:
        report = profile_csv("c\n1\nx\ny\n")
        self.assertEqual(column(report, "c")["type"], "string")
        self.assertEqual(anomalies_of(report, "type_drift"), [])

    def test_int_column_drift_to_float_is_not_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(anomalies_of(report, "type_drift"), [])

    def test_anomalies_sorted_by_line(self) -> None:
        report = profile_csv("a,a\n1,2\n3\n")
        lines = [a["line"] for a in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))


class TestEdgeCases(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["type"], "string")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "a,b\n1,x\n2\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv(None)  # type: ignore[arg-type]
        for bad in (-0.1, 1.5, float("nan"), True, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
