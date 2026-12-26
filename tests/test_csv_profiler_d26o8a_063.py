import json
import unittest

from repo_ready.csv_profiler_d26o8a_063 import classify_value, profile_csv


def _anomalies(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("-12"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_null_markers(self) -> None:
        for value in ("", "NA", "n/a", "null", "None"):
            self.assertIsNone(classify_value(value))


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "id,score,active,name\n1,2,true,ann\n2,3.5,false,bob\n3,-1,TRUE,ann\n"
        report = profile_csv(text)
        columns = report["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "score", "active", "name"])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "string"])
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-1.0, 3.5))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("ann", "bob"))
        self.assertEqual(columns[3]["distinct_count"], 2)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_line_numbers(self) -> None:
        text = "age,city\n30,a\n\n40,b\nold,c\n50,d\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (30, 50))
        drift = _anomalies(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(5, 1)])

    def test_tie_between_types_is_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(_anomalies(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _anomalies(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [3, 4])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_field_reports_start_line(self) -> None:
        text = 'a,b\n1,"x\ny"\n2\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in _anomalies(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        duplicates = _anomalies(report, "duplicate_header")
        self.assertEqual([(a["line"], a["column"]) for a in duplicates], [(2, 3), (2, 4), (2, 5)])
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text, null_threshold=0.5)
        high = _anomalies(report, "high_null")
        self.assertEqual([(a["line"], a["column"]) for a in high], [(None, 2)])
        self.assertEqual(report["columns"][1]["null_rate"], 0.666667)
        self.assertEqual(report["anomalies"][-1]["kind"], "high_null")

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        drift = _anomalies(report, "type_drift")
        self.assertEqual([a["line"] for a in drift], [6])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual(report["column_count"], 2)

    def test_explicit_delimiter(self) -> None:
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_deterministic_json(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,,bad\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
