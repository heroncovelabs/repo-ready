import json
import unittest

from repo_ready.csv_profiler_d27o9a_139 import classify_value, profile_csv


def _kinds(report):
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestClassifyValue(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e-3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_column_profiles(self) -> None:
        text = "id,score,active,name\n3,1.5,true,bob\n1,2,false,amy\n2,,TRUE,bob\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["row_count"], 3)
        ident, score, active, name = report["columns"]
        self.assertEqual((ident["type"], ident["min"], ident["max"]), ("int", 1, 3))
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", 1.5, 2.0))
        self.assertEqual(score["null_count"], 1)
        self.assertAlmostEqual(score["null_rate"], 1 / 3)
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 3)
        self.assertEqual((name["type"], name["min"], name["max"]), ("string", "amy", "bob"))
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,label\n1,a\n2,b\noops,3\n4,c\n"
        report = profile_csv(text)
        qty, label = report["columns"]
        self.assertEqual(qty["type"], "int")
        self.assertEqual(qty["type_counts"], {"int": 3, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(label["type"], "string")
        self.assertEqual(_kinds(report), [("type_drift", 4, "qty")])
        drift = report["anomalies"][0]
        self.assertEqual((drift["expected"], drift["found"], drift["value"]), ("int", "string", "oops"))

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        (day,) = report["columns"]
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(_kinds(report), [("type_drift", 5, "day")])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(_kinds(report), [("ragged_row", 3, None), ("ragged_row", 5, None)])
        self.assertEqual(report["anomalies"][0]["found"], 2)
        self.assertEqual(report["anomalies"][1]["found"], 4)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,x,2\n")
        self.assertEqual(_kinds(report), [("duplicate_header", 2, "id")])
        self.assertEqual(report["anomalies"][0]["indices"], [0, 2])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,x\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(_kinds(report), [("high_null", 1, "b")])
        self.assertEqual(report["anomalies"][0]["null_rate"], 0.75)

    def test_multiline_quoted_field_keeps_physical_lines(self) -> None:
        text = 'n,note\n1,"two\nlines"\nx,ok\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(_kinds(report), [("type_drift", 4, "n")])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2\nx,3,4.5\n5,6,\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        lines = [a["line"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
