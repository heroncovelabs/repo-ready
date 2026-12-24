import json
import unittest

from repo_ready.csv_profiler_m23_c09 import classify_value, profile_csv


def _kinds(report: dict) -> list[tuple[str, int, str | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertIsNone(classify_value("  "))
        self.assertIsNone(classify_value("NULL"))
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_column_profiles(self) -> None:
        text = "id,score,ok,when,name\n1,1.5,true,2024-01-02,x\n3,2,false,2023-12-31,y\n2,,true,2024-03-01,x\n"
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual(
            [c["type"] for c in report["columns"]],
            ["int", "float", "bool", "iso_date", "string"],
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["score"]["min"], columns["score"]["max"]), (1.5, 2.0))
        self.assertEqual(columns["score"]["null_count"], 1)
        self.assertEqual(columns["score"]["null_rate"], 0.3333)
        self.assertEqual((columns["ok"]["min"], columns["ok"]["max"]), (False, True))
        self.assertEqual(columns["ok"]["distinct_count"], 2)
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-05-01\n2021-01-31\n\n2022-07-15\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["min"], "2021-01-31")
        self.assertEqual(column["max"], "2024-05-01")
        self.assertEqual(report["row_count"], 3)

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n,v\n1,a\n2,b\nthree,c\n4,2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][0]["max"], 4)
        self.assertEqual(report["columns"][1]["type"], "string")
        self.assertEqual(
            _kinds(report),
            [("type_drift", 4, "n"), ("type_drift", 5, "v")],
        )

    def test_ragged_rows_with_multiline_quoted_field(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n4,x,6\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            _kinds(report),
            [("ragged_row", 4, None), ("ragged_row", 5, None)],
        )
        self.assertIn("expected 2 fields, got 1", report["anomalies"][0]["message"])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(
            _kinds(report),
            [
                ("duplicate_header", 2, "id"),
                ("duplicate_header", 2, "name"),
                ("duplicate_header", 2, "id"),
            ],
        )

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n3,4\n", null_threshold=0.5)
        self.assertEqual(_kinds(report), [("high_null", 1, "b")])
        self.assertEqual(report["columns"][1]["null_rate"], 0.6667)

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"], {"delimiter": "\t"})
        self.assertEqual(profile_csv("a\n1\n")["dialect"], {"delimiter": ","})
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["columns"][1]["max"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,z\n1,x,\n2.5,,y\nfoo,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "z"])
        self.assertEqual(
            _kinds(report),
            [
                ("duplicate_header", 1, "z"),
                ("high_null", 1, "z"),
                ("type_drift", 2, "a"),
                ("ragged_row", 4, None),
                ("type_drift", 4, "z"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
