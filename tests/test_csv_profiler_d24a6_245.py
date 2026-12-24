import json
import unittest

from repo_ready.csv_profiler_d24a6_245 import classify, profile_csv


def by_type(report, kind):
    return [anomaly for anomaly in report["anomalies"] if anomaly["type"] == kind]


class TestClassify(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify("42"), "int")
        self.assertEqual(classify("-3.5e2"), "float")
        self.assertEqual(classify("TRUE"), "bool")
        self.assertEqual(classify("2024-02-29"), "iso_date")
        self.assertEqual(classify("2023-02-29"), "string")
        self.assertEqual(classify("nan"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-03,bob\n"
            "2,10,false,2023-12-31,alice\n"
            "3,,yes,2024-06-01,bob\n"
        )
        columns = profile_csv(text)["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (9.5, 10.0))
        self.assertEqual(columns[1]["null_count"], 1)
        self.assertEqual(columns[1]["null_rate"], 0.333333)
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("2023-12-31", "2024-06-01"))
        self.assertEqual(columns[4]["distinct_count"], 2)
        self.assertEqual((columns[4]["min"], columns[4]["max"]), ("alice", "bob"))

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][0]["max"], 4)
        drift = by_type(report, "type_drift")
        self.assertEqual(
            [(d["line"], d["column"], d["actual"]) for d in drift],
            [(4, "qty", "string"), (5, "label", "int")],
        )

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n"multi\nline",2\n4,5,6,7\n'
        report = profile_csv(text)
        ragged = by_type(report, "ragged_row")
        self.assertEqual(
            [(r["line"], r["expected"], r["actual"]) for r in ragged],
            [(4, 3, 2), (6, 3, 4)],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,x,2\n")
        self.assertEqual(
            by_type(report, "duplicate_header"),
            [{"type": "duplicate_header", "line": 1, "column": "id", "indexes": [0, 2]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        high = by_type(profile_csv(text), "high_null")
        self.assertEqual(high, [{"type": "high_null", "column": "b", "index": 1, "null_rate": 0.666667}])
        self.assertEqual(by_type(profile_csv(text, null_threshold=0.7), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        column = profile_csv("a,b\n")["columns"][0]
        self.assertEqual(column["null_rate"], 0.0)
        self.assertIsNone(column["min"])
        self.assertEqual(column["type"], "string")

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2024-05-06\n2;2024-05-07\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["columns"][1]["type"], "iso_date")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2.5,2024-01-01\nfoo,,\n3\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
