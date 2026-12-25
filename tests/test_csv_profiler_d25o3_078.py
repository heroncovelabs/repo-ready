import json
import unittest

from repo_ready.csv_profiler_d25o3_078 import classify_value, profile_csv


def anomalies_of(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertIsNone(classify_value("  "))
        self.assertIsNone(classify_value("N/A"))
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5e2"), "float")
        self.assertEqual(classify_value(".5"), "float")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("1e999"), "string")
        self.assertEqual(classify_value("hello"), "string")


class ProfileCsvTestCase(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,day,name\n"
            "1,2.5,true,2024-01-03,bob\n"
            "2,3,false,2023-12-31,alice\n"
            "3,,TRUE,2024-02-29,bob\n"
        )
        columns = profile_csv(text)["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "day", "name"])
        self.assertEqual([c["index"] for c in columns], [0, 1, 2, 3, 4])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "iso_date", "string"])
        id_col, price, active, day, name = columns
        self.assertEqual((id_col["min"], id_col["max"]), (1, 3))
        self.assertEqual((price["min"], price["max"]), (2.5, 3.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(active["distinct_count"], 3)
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual((name["min"], name["max"]), ("alice", "bob"))
        self.assertEqual(name["distinct_count"], 2)

    def test_mixed_types_report_type_drift(self) -> None:
        text = "n,label\n1,x\n2,y\nabc,z\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual((report["columns"][0]["min"], report["columns"][0]["max"]), (1, 4))
        self.assertEqual(report["columns"][1]["type"], "string")
        self.assertEqual(
            anomalies_of(report, "type_drift"),
            [{
                "kind": "type_drift",
                "line": 4,
                "column": "n",
                "column_index": 0,
                "value": "abc",
                "expected": "int",
                "found": "string",
            }],
        )

    def test_iso_date_drift(self) -> None:
        text = "when\n2024-01-01\n2024-13-01\n2024-03-05\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-03-05"))
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(3, "2024-13-01")])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected_fields"], a["actual_fields"]) for a in ragged],
            [(3, 3, 2), (5, 3, 4)],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_follow_multiline_records(self) -> None:
        text = 'a,b\n"multi\nline",1\nx,y,z\n'
        ragged = anomalies_of(profile_csv(text), "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        duplicates = anomalies_of(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"], a["column_index"], a["first_index"]) for a in duplicates],
            [(1, "id", 2, 0), (1, "name", 3, 1), (1, "id", 4, 0)],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,null\n3,x\n"
        report = profile_csv(text)
        high = anomalies_of(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertEqual(high[0]["line"], 1)
        self.assertEqual(high[0]["null_rate"], 0.666667)
        self.assertEqual(high[0]["null_lines"], [2, 3])
        self.assertEqual(anomalies_of(profile_csv(text, high_null_threshold=0.9), "high_null"), [])

    def test_dialect_sniffing_and_override(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"], {"delimiter": "|", "quotechar": '"'})
        self.assertEqual(report["columns"][1]["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,a,2024-01-01\n2.5,,\nbad,c,d,e\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        lines = [a["line"] for a in first["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
