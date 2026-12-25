import json
import unittest

from repo_ready.csv_profiler_d25o4_051 import classify_value, profile_csv


def _kinds(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertIsNone(classify_value(""))
        self.assertIsNone(classify_value("N/A"))


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_column_stats(self) -> None:
        text = "id,score,active,name\n1,2.5,true,bob\n2,3,false,amy\n3,,true,bob\n"
        report = profile_csv(text)
        id_col, score, active, name = report["columns"]
        self.assertEqual((id_col["type"], id_col["min"], id_col["max"]), ("int", 1, 3))
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (2.5, 3.0))
        self.assertEqual(score["null_count"], 1)
        self.assertEqual(score["null_rate"], 0.333333)
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual(active["distinct_count"], 2)
        self.assertEqual((name["type"], name["min"], name["max"]), ("string", "amy", "bob"))
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        drift = _kinds(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 5)
        self.assertEqual(drift[0]["actual"], "string")

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,flag\n1,true\n2,false\nabc,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "bool"])
        drift = _kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["column"], a["expected"], a["actual"], a["value"]) for a in drift],
            [(4, "qty", "int", "string", "abc"), (5, "flag", "bool", "int", "7")],
        )
        self.assertEqual(report["columns"][0]["max"], 4)

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected"], a["actual"]) for a in ragged], [(3, 3, 2), (5, 3, 4)]
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_follow_multiline_records(self) -> None:
        text = 'a,b\n"x\ny",1\nz,oops\n'
        report = profile_csv(text)
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, "b")])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        dup = _kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"], a["indices"]) for a in dup],
            [(2, "id", [0, 2]), (2, "name", [1, 3])],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        high = _kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["column"], high[0]["lines"]), ("b", [2, 3]))
        self.assertEqual(high[0]["null_rate"], 0.666667)
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.7), "high_null"), [])

    def test_dialect_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["header"], ["a", "b"])

    def test_deterministic_json(self) -> None:
        text = "a,a,b\n1,x,\n2.5,y\nfoo,z,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        kinds = [a["kind"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(
            kinds, ["duplicate_header", "ragged_row", "type_drift", "high_null"]
        )


if __name__ == "__main__":
    unittest.main()
