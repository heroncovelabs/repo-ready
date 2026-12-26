import json
import unittest

from repo_ready.csv_profiler_d26o8b_127 import profile_csv, to_json


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def kinds(report: dict) -> list[tuple[str, int]]:
    return [(a["kind"], a["line"]) for a in report["anomalies"]]


class TestMixedTypes(unittest.TestCase):
    def test_infers_each_type(self) -> None:
        text = (
            "id,price,active,signed_on,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.25,no,2024-02-03,beta\n"
            "3,3,yes,2024-03-04,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual(column(report, "signed_on")["type"], "iso_date")
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_bounds_and_distinct_counts(self) -> None:
        text = "n,d,s\n3,2024-05-01,pear\n-1,2023-12-31,apple\n3,2024-01-15,pear\n"
        report = profile_csv(text)
        n = column(report, "n")
        self.assertEqual((n["min"], n["max"], n["distinct"]), (-1, 3, 2))
        d = column(report, "d")
        self.assertEqual((d["min"], d["max"], d["distinct"]), ("2023-12-31", "2024-05-01", 3))
        s = column(report, "s")
        self.assertEqual((s["min"], s["max"], s["distinct"]), ("apple", "pear", 2))

    def test_null_rate_and_null_tokens(self) -> None:
        text = "a,b\n1,x\n,\nNA,y\n4,z\n"
        report = profile_csv(text)
        a = column(report, "a")
        self.assertEqual((a["count"], a["nulls"], a["null_rate"]), (4, 2, 0.5))
        self.assertEqual((a["type"], a["min"], a["max"]), ("int", 1, 4))
        self.assertEqual(column(report, "b")["nulls"], 1)

    def test_all_null_column_is_string_with_no_bounds(self) -> None:
        report = profile_csv("a,b\n,1\n,2\n")
        a = column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"], a["max"]), ("string", 1.0, None, None))
        self.assertEqual(a["distinct"], 0)

    def test_columns_keep_header_order_and_index(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])
        self.assertEqual(report["header"], ["z", "a", "m"])
        self.assertEqual(report["row_count"], 1)

    def test_bool_column_drift_and_case_insensitive_tokens(self) -> None:
        report = profile_csv("flag\nTRUE\nno\nYes\nfalse\nmaybe\n")
        self.assertEqual(column(report, "flag")["type"], "bool")
        self.assertEqual(kinds(report), [("type_drift", 6)])
        self.assertEqual(report["anomalies"][0]["value"], "maybe")
        self.assertEqual(report["anomalies"][0]["expected"], "bool")

    def test_float_column_with_integer_looking_values(self) -> None:
        report = profile_csv("v\n1.0\n2.5\n3\n")
        self.assertEqual(column(report, "v")["type"], "float")
        self.assertEqual(report["anomalies"], [])


class TestIsoDates(unittest.TestCase):
    def test_iso_date_bounds_are_iso_strings(self) -> None:
        report = profile_csv("when\n2024-02-29\n2023-06-01\n")
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-06-01", "2024-02-29"))

    def test_invalid_calendar_date_is_drift(self) -> None:
        text = "when\n2024-01-01\n2024-02-30\n2024-03-01\n2024-04-01\n2024-05-01\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "when")["type"], "iso_date")
        self.assertEqual(kinds(report), [("type_drift", 3)])
        self.assertEqual(report["anomalies"][0]["value"], "2024-02-30")
        self.assertEqual(report["anomalies"][0]["expected"], "iso_date")

    def test_slash_dates_are_not_iso(self) -> None:
        report = profile_csv("when\n2024/01/01\n2024/01/02\n")
        self.assertEqual(column(report, "when")["type"], "string")


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows_report_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"],
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )

    def test_blank_lines_are_counted_but_not_rows(self) -> None:
        text = "a,b\n1,2\n\n3,4\n\n5,6\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])
        text_ragged = "a,b\n\n1\n"
        self.assertEqual(
            kinds(profile_csv(text_ragged, high_null_threshold=1.0)), [("ragged_row", 3)]
        )

    def test_quoted_newline_counts_physical_lines(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 4)])


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicate_header_reports_line_one(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "column": 2,
                    "name": "id",
                    "first_column": 0,
                }
            ],
        )

    def test_columns_still_profiled_for_duplicates(self) -> None:
        report = profile_csv("x,x\n1,2\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "x"])


class TestHighNullAndDrift(unittest.TestCase):
    def test_high_null_column_flagged_above_threshold(self) -> None:
        text = "a,b\n1,\n2,\n3,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "high_null_column",
                    "line": 1,
                    "column": 1,
                    "name": "b",
                    "null_rate": round(2 / 3, 6),
                    "threshold": 0.5,
                }
            ],
        )

    def test_exact_threshold_is_not_flagged(self) -> None:
        report = profile_csv("a,b\n1,\n2,9\n", high_null_threshold=0.5)
        self.assertEqual(column(report, "b")["null_rate"], 0.5)
        self.assertEqual(report["anomalies"], [])

    def test_custom_threshold(self) -> None:
        report = profile_csv("a,b\n1,\n2,9\n", high_null_threshold=0.4)
        self.assertEqual(kinds(report), [("high_null_column", 1)])

    def test_invalid_threshold_raises(self) -> None:
        for bad in (-0.1, 1.1, True, "0.5", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv("a\n1\n", high_null_threshold=bad)  # type: ignore[arg-type]

    def test_type_drift_rows_with_exact_lines(self) -> None:
        text = "n\n1\n2\n3\n4\noops\n5\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "type_drift", "line": 6, "column": 0, "value": "oops", "expected": "int"}],
        )


class TestEmptyAndMalformed(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["header"], [])
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 0)

    def test_blank_only_text(self) -> None:
        report = profile_csv("\n\n  \n")
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)

    def test_non_string_text_raises(self) -> None:
        for bad in (None, b"a,b\n1,2\n", 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile_csv(bad)  # type: ignore[arg-type]


class TestDialectAndSerialization(unittest.TestCase):
    def test_semicolon_dialect_detected(self) -> None:
        text = "a;b;c\n1;2;3\n4;5;6\n7;8;9\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b", "c"])
        self.assertEqual(report["dialect"]["lineterminator"], "\n")

    def test_default_dialect_for_single_column(self) -> None:
        report = profile_csv("solo\n1\n2\n")
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(report["dialect"]["quotechar"], '"')

    def test_crlf_terminator(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n")
        self.assertEqual(report["dialect"]["lineterminator"], "\r\n")

    def test_report_is_json_and_deterministic(self) -> None:
        text = "a,a\n1\n"
        first = to_json(profile_csv(text))
        second = to_json(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first)["anomalies"][0]["kind"], "duplicate_header")


if __name__ == "__main__":
    unittest.main()
