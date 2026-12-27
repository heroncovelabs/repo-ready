import json
import unittest

from repo_ready.csv_profiler_d27o9a_090 import infer_type, profile_csv


def kinds(report: dict) -> list[tuple[str, int, int | None]]:
    return [(item["kind"], item["line"], item["column"]) for item in report["anomalies"]]


class InferTypeTestCase(unittest.TestCase):
    def test_cell_types(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            ".5": "float",
            "1e3": "float",
            "TRUE": "bool",
            "no": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-5": "string",
            "hello": "string",
            "": None,
            " NA ": None,
            "null": None,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(infer_type(value), expected)


class ProfileCsvTestCase(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,active,label\n1,2.5,true,b\n2,3,false,a\n3,,yes,a\n"
        report = profile_csv(text)
        columns = {column["name"]: column for column in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "label"])
        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["score"]["type"], "float")
        self.assertEqual((columns["score"]["min"], columns["score"]["max"]), (2.5, 3.0))
        self.assertEqual(columns["score"]["null_count"], 1)
        self.assertEqual(columns["score"]["null_rate"], 0.333333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["label"]["type"], "string")
        self.assertEqual(columns["label"]["distinct_count"], 2)
        self.assertEqual((columns["label"]["min"], columns["label"]["max"]), ("a", "b"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_reports_line(self) -> None:
        text = "id,qty\n1,10\n2,oops\n\n3,30\n4,40\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("type_drift", 3, 2)])
        drift = report["anomalies"][0]
        self.assertEqual((drift["value"], drift["expected"], drift["actual"]), ("oops", "int", "string"))
        self.assertEqual(report["columns"][1]["min"], 10)
        self.assertEqual(report["columns"][1]["max"], 40)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 3, None), ("ragged_row", 4, None)])
        self.assertEqual(report["anomalies"][0]["actual"], 2)
        self.assertEqual(report["anomalies"][1]["actual"], 4)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'id,note\n1,"first\nsecond"\n2,ok,extra\n'
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("ragged_row", 4, None)])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("name,age,name,name\nx,1,y,z\n")
        self.assertEqual(kinds(report), [("duplicate_header", 1, 3), ("duplicate_header", 1, 4)])
        self.assertEqual(report["anomalies"][0]["first_column"], 1)
        self.assertEqual(len(report["columns"]), 4)

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(kinds(report), [("high_null", 1, 2)])
        self.assertEqual(report["anomalies"][0]["null_rate"], 0.666667)
        self.assertEqual(kinds(profile_csv(text, null_threshold=0.7)), [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-01-15\nnot-a-date\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(kinds(report), [("type_drift", 5, 1)])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual((report["row_count"], report["columns"], report["anomalies"]), (0, [], []))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0]["type"], None)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["max"], 2)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "k,k,v\n1,2\n2,x,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
