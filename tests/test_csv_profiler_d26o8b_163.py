import json
import unittest

from repo_ready.csv_profiler_d26o8b_163 import classify_value, profile_csv


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value(" -42 "), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for raw in ("", "  ", "NULL", "None", "na", "N/A"):
            self.assertIsNone(classify_value(raw), raw)


class ProfileCsvTestCase(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = "id,score,active,name\n1,2.5,true,ann\n2,3,false,bob\n3,10.25,true,ann\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])
        id_col, score, active, name = report["columns"]
        self.assertEqual(
            id_col,
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", 2.5, 10.25))
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        self.assertEqual((name["type"], name["distinct_count"]), ("string", 2))
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))

    def test_type_drift_line_numbers(self) -> None:
        text = "id,qty\n1,5\n2,oops\n\n3,7\n4,true\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][1]["type"], "int")
        self.assertEqual((report["columns"][1]["min"], report["columns"][1]["max"]), (5, 7))
        drift = kinds(report, "type_drift")
        self.assertEqual([(item["line"], item["actual"], item["value"]) for item in drift],
                         [(3, "string", "oops"), (6, "bool", "true")])
        self.assertEqual(drift[0]["expected"], "int")

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(item["line"], item["expected"], item["actual"]) for item in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_field_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n"z",2,3\n'
        report = profile_csv(text)
        self.assertEqual(kinds(report, "ragged_row")[0]["line"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name, id ,name\n1,a,2,b\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(item["line"], item["column"], item["name"], item["first_column"]) for item in dupes],
            [(1, 2, "id", 0), (1, 3, "name", 1)],
        )
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3])

    def test_high_null_columns(self) -> None:
        text = "\nid,note\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        high = kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], 1)
        self.assertEqual(high[0]["line"], 2)
        self.assertEqual(high[0]["null_rate"], 0.666667)
        self.assertEqual(high[0]["null_lines"], [3, 4])
        self.assertEqual(kinds(profile_csv(text, high_null_threshold=0.9), "high_null"), [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-13-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        drift = kinds(report, "type_drift")
        self.assertEqual([(item["line"], item["actual"]) for item in drift], [(4, "string")])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["column_count"], 2)
        self.assertEqual([column["type"] for column in header_only["columns"]], ["string", "string"])
        self.assertEqual(header_only["anomalies"], [])

    def test_delimiter_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([column["name"] for column in report["columns"]], ["a", "b"])

    def test_deterministic_json(self) -> None:
        text = "b,a,a\n1,x,2024-01-01\n2.5,,y\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [item["line"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
