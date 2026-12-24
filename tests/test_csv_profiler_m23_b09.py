import json
import unittest

from repo_ready.csv_profiler_m23_b09 import profile_csv

REPORT_KEYS = {"dialect", "header_line", "row_count", "column_count", "columns", "anomalies"}
COLUMN_KEYS = {"index", "name", "type", "type_counts", "null_count", "null_rate", "distinct_count", "min", "max"}
ANOMALY_KEYS = {"kind", "line", "column", "message"}


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict) -> list[tuple[str, int, object]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class InferenceTests(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = "id,score,active,joined,name\n3,1.5,true,2024-02-29,bob\n1,2,FALSE,2023-12-01,alice\n2,-0.5,true,2024-01-15,bob\n"
        report = profile_csv(text)
        self.assertEqual(set(report), REPORT_KEYS)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])
        for col in report["columns"]:
            self.assertEqual(set(col), COLUMN_KEYS)

        self.assertEqual((column(report, "id")["type"], column(report, "id")["min"], column(report, "id")["max"]), ("int", 1, 3))
        score = column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", -0.5, 2.0))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"], active["distinct_count"]), ("bool", False, True, 2))
        name = column(report, "name")
        self.assertEqual((name["type"], name["distinct_count"], name["min"], name["max"]), ("string", 2, "alice", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "d\n2024-03-01\n2023-11-30\n2024-02-29\n"
        col = profile_csv(text)["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-11-30", "2024-03-01"))

    def test_invalid_calendar_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-29\n2024-01-01\n")
        col = report["columns"][0]
        self.assertEqual(col["type_counts"]["string"], 1)
        self.assertEqual(col["type_counts"]["iso_date"], 1)
        # Ties go to the more general type.
        self.assertEqual(col["type"], "string")
        self.assertEqual(kinds(report), [("type_drift", 3, "d")])

    def test_null_rate_and_distinct(self) -> None:
        text = "a,b\n1,\n1,NA\n2,null\n,x\n"
        report = profile_csv(text, high_null_threshold=0.9)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(report["anomalies"], [])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        col = profile_csv("a\n\"\"\nnull\n")["columns"][0]
        self.assertEqual((col["type"], col["min"], col["max"], col["null_rate"]), ("string", None, None, 1.0))


class AnomalyTests(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        text = "v\n1\n2\nabc\n3\ntrue\n"
        report = profile_csv(text)
        col = report["columns"][0]
        self.assertEqual(col["type"], "int")
        self.assertEqual((col["min"], col["max"]), (1, 3))
        self.assertEqual(kinds(report), [("type_drift", 4, "v"), ("type_drift", 6, "v")])
        self.assertIn("'abc' is string, expected int", report["anomalies"][0]["message"])

    def test_int_and_float_mix_widens_to_float(self) -> None:
        report = profile_csv("v\n1\n2.5\n3\n")
        col = report["columns"][0]
        self.assertEqual((col["type"], col["min"], col["max"]), ("float", 1.0, 3.0))
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3, None), ("ragged_row", 5, None)])
        self.assertEqual(report["anomalies"][0]["message"], "expected 3 fields, found 2")
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(column(report, "c")["max"], 8)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("x,y,x,x\n1,2,3,4\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1, "x"), ("duplicate_header", 1, "x")])
        self.assertIn("column 3", report["anomalies"][0]["message"])
        self.assertIn("column 4", report["anomalies"][1]["message"])
        self.assertEqual([c["max"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n")
        self.assertEqual(kinds(report), [("high_null_column", 1, "b")])
        self.assertEqual(profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.7)["anomalies"], [])

    def test_line_numbers_account_for_blank_lines_and_multiline_fields(self) -> None:
        text = "\n\nid,note\n1,\"line one\nline two\"\n\nx,ok\n2,fine\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(kinds(report), [("type_drift", 7, "id")])

    def test_anomalies_sorted_by_line_then_column(self) -> None:
        text = "a,a\nx,\n1,2,3\n2,\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report),
            [
                ("duplicate_header", 1, "a"),
                ("high_null_column", 1, "a"),
                ("type_drift", 2, "a"),
                ("ragged_row", 3, None),
            ],
        )
        for anomaly in report["anomalies"]:
            self.assertEqual(set(anomaly), ANOMALY_KEYS)


class DialectAndInputTests(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual((report["row_count"], report["column_count"]), (0, 0))
            self.assertEqual((report["columns"], report["anomalies"]), ([], []))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv('"a,b"|c\n1|2\n')["dialect"]["delimiter"], "|")
        self.assertEqual(profile_csv("a,b;c\n", delimiter=";")["column_count"], 2)

    def test_crlf_line_endings(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n3\r\n")
        self.assertEqual(kinds(report), [("ragged_row", 3, None)])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,d,v\n1,2024-01-01,1.5\n2,bad,\n1,2024-01-02,x\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(json.loads(first)["columns"][1]["type"], "iso_date")

    def test_argument_validation(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(b"a,b\n")
        with self.assertRaises(ValueError):
            profile_csv("a\n", delimiter=",,")
        with self.assertRaises(ValueError):
            profile_csv("a\n", high_null_threshold=1.5)
        with self.assertRaises(TypeError):
            profile_csv("a\n", high_null_threshold=True)


if __name__ == "__main__":
    unittest.main()
