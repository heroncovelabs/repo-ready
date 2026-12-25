import json
import unittest

from repo_ready.csv_profiler_d24e1_257 import profile_csv


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report):
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = (
            "id,price,active,born,name\n"
            "3,1.5,true,2020-01-31,carol\n"
            "1,2,FALSE,1999-12-01,alice\n"
            "2,-0.5e1,true,2021-06-15,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("born", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(column(report, "price")["min"], -5.0)
        self.assertEqual(column(report, "price")["max"], 2.0)
        self.assertEqual(column(report, "active")["min"], False)
        self.assertEqual(column(report, "active")["max"], True)
        self.assertEqual(column(report, "born")["min"], "1999-12-01")
        self.assertEqual(column(report, "born")["max"], "2021-06-15")
        self.assertEqual(column(report, "name")["min"], "alice")
        self.assertEqual(column(report, "active")["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        text = "d\n2024-02-29\n2023-02-29\n2024-13-01\n2024-01-05\n2024-03-10\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(
            kinds(report),
            [("type_drift", 3, "d"), ("type_drift", 4, "d")],
        )
        self.assertEqual(column(report, "d")["min"], "2024-01-05")
        self.assertEqual(column(report, "d")["max"], "2024-03-10")

    def test_mixed_types_without_majority_are_string(self) -> None:
        report = profile_csv("v\n1\ntrue\nabc\n2020-01-01\n")
        col = column(report, "v")
        self.assertEqual(col["type"], "string")
        self.assertEqual((col["min"], col["max"]), ("1", "true"))
        self.assertEqual(report["anomalies"], [])

    def test_non_finite_and_odd_numbers_are_strings(self) -> None:
        report = profile_csv("v\nnan\ninf\n1_000\n")
        self.assertEqual(column(report, "v")["type"], "string")

    def test_nulls_and_null_rate(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3, n/a \n4,x\n", null_threshold=0.9)
        col = column(report, "b")
        self.assertEqual(col["null_count"], 3)
        self.assertEqual(col["null_rate"], 0.75)
        self.assertEqual(col["distinct_count"], 1)
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])


class TestAnomalies(unittest.TestCase):
    def test_type_drift_lines(self) -> None:
        text = "n,s\n1,a\n2,b\nx,c\n4.5,d\n5,e\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "float")
        self.assertEqual(kinds(report), [("type_drift", 4, "n")])
        self.assertEqual(column(report, "n")["max"], 5.0)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3, None), ("ragged_row", 4, None)])
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(column(report, "c")["max"], 8)

    def test_line_numbers_account_for_blank_lines_and_multiline_fields(self) -> None:
        text = '\na,b\n1,"two\nlines"\n\n3\n'
        report = profile_csv(text, null_threshold=1.0)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(kinds(report), [("ragged_row", 6, None)])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(
            kinds(report),
            [
                ("duplicate_header", 1, "id"),
                ("duplicate_header", 1, "name"),
                ("duplicate_header", 1, "id"),
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(kinds(report), [("high_null", 1, "b")])
        self.assertEqual(report["anomalies"][0]["null_lines"], [2, 3])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class TestEmptyAndDialect(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(c["name"], c["type"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("a", "string", 0.0, None), ("b", "string", 0.0, None)],
        )
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(column(report, "a")["type"], "int")

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_json(self) -> None:
        text = "x,x\n1,2\n3\nfoo,4\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(profile_csv(text)),
            [
                ("duplicate_header", 1, "x"),
                ("ragged_row", 3, None),
                ("type_drift", 4, "x"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
