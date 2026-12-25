import json
import unittest

from repo_ready.csv_profiler_d24e1_345 import profile_csv

COLUMN_KEYS = {"index", "name", "type", "null_count", "null_rate", "distinct_count", "min", "max"}
ANOMALY_KEYS = {"kind", "line", "column", "message"}


def kinds_and_lines(report: dict) -> list[tuple[str, int, int | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,2,no,2023-12-31,alice\n"
            "2,-0.25,Yes,2024-01-15,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["anomalies"], [])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)
        columns = report["columns"]
        for column in columns:
            self.assertEqual(set(column), COLUMN_KEYS)
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in columns], [0, 1, 2, 3, 4])
        self.assertEqual(
            [c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-0.25, 2.0))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("alice", "carol"))

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        text = "d\n2024-01-01\n2024-02-30\n2024-03-05\n2024/03/06\n2023-07-04\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-07-04", "2024-03-05"))
        self.assertEqual(
            kinds_and_lines(report), [("type_drift", 3, 0), ("type_drift", 5, 0)],
        )

    def test_null_rates_and_distinct_counts(self) -> None:
        text = "a,b\n1,x\n,x\nNULL,y\n n/a ,\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (3, 0.75, 1))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (1, 0.25, 2))
        self.assertEqual(kinds_and_lines(report), [("high_null", 1, 0)])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        column = report["columns"][1]
        self.assertEqual(column["type"], "string")
        self.assertEqual((column["min"], column["max"], column["distinct_count"]), (None, None, 0))
        self.assertEqual(column["null_rate"], 1.0)

    def test_non_finite_floats_are_strings(self) -> None:
        report = profile_csv("v\ninf\nnan\n1e999\n")
        self.assertEqual(report["columns"][0]["type"], "string")


class TestMixedTypes(unittest.TestCase):
    def test_int_and_float_widen_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "float")
        self.assertEqual((column["min"], column["max"]), (1.0, 3.0))
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_reports_exact_lines(self) -> None:
        text = "age,flag\n30,true\nthirty,false\n41,maybe\n52,true\n"
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "bool"])
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (30, 52))
        self.assertEqual(
            kinds_and_lines(report), [("type_drift", 3, 0), ("type_drift", 4, 1)],
        )
        self.assertIn("expected int, got string 'thirty'", report["anomalies"][0]["message"])

    def test_tied_kinds_resolve_to_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nabc\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_line_numbers_skip_blank_lines_and_follow_multiline_records(self) -> None:
        text = 'n,note\n\n1,"two\nlines"\n\nx,ok\n2,fine\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(kinds_and_lines(report), [("type_drift", 6, 0)])


class TestRaggedRows(unittest.TestCase):
    def test_short_and_long_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(kinds_and_lines(report), [("ragged_row", 3, None), ("ragged_row", 4, None)])
        self.assertEqual(report["anomalies"][0]["message"], "expected 3 fields, got 2")
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual(report["columns"][2]["max"], 12)


class TestDuplicateHeaders(unittest.TestCase):
    def test_duplicates_reported_per_repeat(self) -> None:
        report = profile_csv("id,name,id,id\n1,a,2,3\n")
        self.assertEqual(
            kinds_and_lines(report),
            [("duplicate_header", 1, 2), ("duplicate_header", 1, 3)],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "id"])
        self.assertEqual([c["max"] for c in report["columns"]], [1, "a", 2, 3])

    def test_header_line_after_leading_blank_lines(self) -> None:
        report = profile_csv("\n\nx,x\n1,2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(kinds_and_lines(report), [("duplicate_header", 3, 1)])


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header_line"], None)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["anomalies"], [])


class TestDialectAndDeterminism(unittest.TestCase):
    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|x\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(len(report["columns"]), 2)

    def test_single_column_falls_back_to_comma(self) -> None:
        report = profile_csv("value\n1\n2\n")
        self.assertEqual(report["dialect"]["delimiter"], ",")

    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "a,a,c\n1,2026-01-01,true\nx,,\n1.5,2026-02-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        for anomaly in json.loads(first)["anomalies"]:
            self.assertEqual(set(anomaly), ANOMALY_KEYS)

    def test_high_null_threshold_is_configurable(self) -> None:
        flagged = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.5)
        self.assertEqual(kinds_and_lines(flagged), [("high_null", 1, 1)])
        relaxed = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.9)
        self.assertEqual(relaxed["anomalies"], [])


if __name__ == "__main__":
    unittest.main()
