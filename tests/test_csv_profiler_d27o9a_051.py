import json
import unittest

from repo_ready.csv_profiler_d27o9a_051 import classify_value, profile_csv


def _kinds(report, kind):
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "  ", "NULL", "None", "na", "N/A"):
            self.assertIsNone(classify_value(value))


class TestProfileCsv(unittest.TestCase):
    def test_column_profiles(self) -> None:
        text = "id,score,active,name\n1,2.5,true,ann\n2,3,false,bob\n3,,true,ann\n"
        report = profile_csv(text)
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "name"])
        id_col, score, active, name = report["columns"]
        self.assertEqual((id_col["type"], id_col["min"], id_col["max"]), ("int", 1, 3))
        self.assertEqual(id_col["distinct_count"], 3)
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", 2.5, 3.0))
        self.assertEqual((score["null_count"], score["null_rate"]), (1, 0.3333))
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 2)
        self.assertEqual((name["type"], name["min"], name["max"]), ("string", "ann", "bob"))
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_drift(self) -> None:
        text = "id,value\n1,10\n2,abc\n3,20\n4,true\n"
        report = profile_csv(text)
        value = report["columns"][1]
        self.assertEqual(value["type"], "int")
        self.assertEqual((value["min"], value["max"]), (10, 20))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(d["line"], d["actual"], d["value"]) for d in drift],
                         [(3, "string", "abc"), (5, "bool", "true")])
        self.assertTrue(all(d["expected"] == "int" and d["column"] == 2 for d in drift))

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([(r["line"], r["expected"], r["actual"]) for r in ragged],
                         [(3, 3, 2), (4, 3, 4)])
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = '\nname,note\nann,"line one\nline two"\n\nbob,x,extra\n'
        report = profile_csv(text, delimiter=",")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([r["line"] for r in ragged], [6])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        dupes = _kinds(report, "duplicate_header")
        self.assertEqual([(d["line"], d["column"], d["name"]) for d in dupes],
                         [(1, 3, "id"), (1, 4, "name"), (1, 5, "id")])
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        high = _kinds(report, "high_null")
        self.assertEqual([(h["line"], h["name"], h["null_rate"]) for h in high],
                         [(1, "b", 0.6667)])
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.9), "high_null"), [])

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
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day,label\n2024-03-01,a\n2023-12-31,b\n2024-13-01,c\n2024-01-15,d\n"
        report = profile_csv(text)
        day = report["columns"][0]
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "2024-13-01")])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "b,a,b\n1,x\n2.5,y,z\n,true,w\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [item["line"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
