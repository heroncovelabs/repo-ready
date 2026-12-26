import json
import unittest

from repo_ready.csv_profiler_d26o8b_063 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict) -> list[tuple[str, int, str | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class ClassifyValueTestCase(unittest.TestCase):
    def test_types(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "1e999": "string",
            "nan": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)

    def test_nulls(self) -> None:
        for value in ("", "  ", "NA", "n/a", "null", "None"):
            with self.subTest(value=value):
                self.assertIsNone(classify_value(value))


class ProfileCsvTestCase(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {
                "index": 1,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "1,2.5,true,2024-01-05,bob\n"
            "2,3,false,2023-12-31,alice\n"
            "3,,TRUE,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "score", "active", "joined", "name"])
        self.assertEqual(
            [col["type"] for col in report["columns"]], ["int", "float", "bool", "iso_date", "string"]
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        score = column(report, "score")
        self.assertEqual((score["min"], score["max"]), (2.5, 3.0))
        self.assertEqual(score["null_count"], 1)
        self.assertEqual(score["null_rate"], 0.333333)
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual((column(report, "name")["min"], column(report, "name")["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("when\n2024-02-29\n2021-07-04\n2030-01-01\n2023-02-30\n")
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2021-07-04", "2030-01-01"))
        self.assertEqual(kinds(report), [("type_drift", 5, "when")])
        self.assertEqual(report["anomalies"][0]["actual"], "string")

    def test_type_drift_lines(self) -> None:
        text = "n,label\n1,a\n2,b\n\nx,c\n4,d\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "n")["max"], 4)
        drift = report["anomalies"]
        self.assertEqual(kinds(report), [("type_drift", 5, "n")])
        self.assertEqual((drift[0]["expected"], drift[0]["actual"], drift[0]["value"]), ("int", "string", "x"))

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual([(a["line"], a["expected"], a["actual"]) for a in ragged], [(3, 3, 2), (4, 3, 4)])
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_record_line_numbers(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(kinds(report)[0], ("ragged_row", 4, None))

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name, id ,name,x\n1,a,2,b,c\n")
        dupes = [a for a in report["anomalies"] if a["kind"] == "duplicate_header"]
        self.assertEqual(
            [(a["line"], a["column"], a["positions"]) for a in dupes], [(1, "id", [1, 3]), (1, "name", [2, 4])]
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_header_after_blank_lines(self) -> None:
        report = profile_csv("\n\na,a\n1,2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(kinds(report), [("duplicate_header", 3, "a")])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        high = [a for a in report["anomalies"] if a["kind"] == "high_null"]
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["column"], high[0]["line"], high[0]["null_lines"]), ("b", 2, [2, 3]))
        self.assertEqual(high[0]["null_rate"], 0.666667)
        self.assertEqual(profile_csv(text, high_null_threshold=0.9)["anomalies"], [])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["columns"][0]["name"], "a;b")

    def test_crlf_line_numbers(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n3\r\n")
        self.assertEqual(kinds(report), [("ragged_row", 3, None), ("high_null", 3, "b")])

    def test_anomalies_sorted_and_deterministic(self) -> None:
        text = "a,a,b\n1,2,\nz,3\n4,5,\n"
        first = profile_csv(text)
        self.assertEqual(
            kinds(first),
            [
                ("duplicate_header", 1, "a"),
                ("high_null", 2, "b"),
                ("ragged_row", 3, None),
                ("type_drift", 3, "a"),
            ],
        )
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))
        json.loads(json.dumps(first, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
