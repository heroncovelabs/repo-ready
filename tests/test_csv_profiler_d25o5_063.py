import json
import unittest

from repo_ready.csv_profiler_d25o5_063 import classify_value, profile_csv


def _anomalies(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertEqual(classify_value("hello"), "string")
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("N/A"))


class TestProfileCsv(unittest.TestCase):
    def test_column_profiles(self) -> None:
        text = "id,score,active,joined,name\n" \
               "1,1.5,true,2024-01-05,ann\n" \
               "2,2,false,2023-12-31,bob\n" \
               "3,,true,2024-03-01,ann\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        cols = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]],
                         ["id", "score", "active", "joined", "name"])
        self.assertEqual((cols["id"]["type"], cols["id"]["min"], cols["id"]["max"]), ("int", 1, 3))
        self.assertEqual(cols["score"]["type"], "float")
        self.assertEqual((cols["score"]["min"], cols["score"]["max"]), (1.5, 2.0))
        self.assertEqual(cols["score"]["null_count"], 1)
        self.assertEqual(cols["score"]["null_rate"], 0.333333)
        self.assertEqual((cols["active"]["type"], cols["active"]["min"]), ("bool", False))
        self.assertEqual(cols["name"]["distinct_count"], 2)
        self.assertEqual((cols["name"]["min"], cols["name"]["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-30\n2024-02-29\n")
        col = report["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-11-30", "2024-03-01"))

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty\n1\n2\nabc\n4\n2024-01-01\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))
        drift = _anomalies(report, "type_drift")
        self.assertEqual([(a["line"], a["actual"], a["value"]) for a in drift],
                         [(4, "string", "abc"), (6, "iso_date", "2024-01-01")])

    def test_ragged_rows_and_multiline_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"x\ny",8,9,10\n7,8,9\n'
        report = profile_csv(text)
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual([(a["line"], a["expected"], a["actual"]) for a in ragged],
                         [(4, 3, 2), (5, 3, 4)])
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        dupes = _anomalies(report, "duplicate_header")
        self.assertEqual([(a["line"], a["name"], a["columns"]) for a in dupes],
                         [(1, "id", [0, 2]), (1, "name", [1, 3])])
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "\n\na,b\n1,\n2,null\n3,x\n"
        report = profile_csv(text, null_threshold=0.6)
        self.assertEqual(report["header_line"], 3)
        high = _anomalies(report, "high_null")
        self.assertEqual([(a["line"], a["name"], a["null_rate"]) for a in high],
                         [(3, "b", 0.666667)])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,x\n3\n4,5,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [a["line"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
