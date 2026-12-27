import json
import unittest

from repo_ready.csv_profiler_d27o9b_163 import classify_value, profile_csv


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_types(self) -> None:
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
            "2024/01/01": "string",
            "hello": "string",
            "nan": "string",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(classify_value(text), expected)

    def test_nulls(self) -> None:
        for text in ("", "  ", "NULL", "na", "N/A"):
            with self.subTest(text=text):
                self.assertIsNone(classify_value(text))


class ProfileCsvTestCase(unittest.TestCase):
    def test_basic_profile(self) -> None:
        report = profile_csv("id,score,active\n1,2.5,true\n2,3,false\n3,,yes\n")
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])
        by_name = {column["name"]: column for column in report["columns"]}
        self.assertEqual(
            by_name["id"],
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "count": 3,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        self.assertEqual(by_name["score"]["type"], "float")
        self.assertEqual((by_name["score"]["min"], by_name["score"]["max"]), (2.5, 3.0))
        self.assertEqual(by_name["score"]["null_rate"], 0.333333)
        self.assertEqual(by_name["active"]["type"], "bool")
        self.assertEqual((by_name["active"]["min"], by_name["active"]["max"]), (False, True))
        self.assertEqual(by_name["active"]["distinct_count"], 3)

    def test_columns_follow_header_order(self) -> None:
        report = profile_csv("z,a,m\n1,2,3\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["z", "a", "m"])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_mixed_types_report_drift(self) -> None:
        report = profile_csv("value,label\n1,a\n2,b\nx,c\n4,1\n")
        value = report["columns"][0]
        self.assertEqual(value["type"], "int")
        self.assertEqual((value["min"], value["max"]), (1, 4))
        self.assertEqual(value["distinct_count"], 4)
        drift = kinds(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["column"], "value")
        self.assertEqual(drift[0]["column_index"], 0)
        label = report["columns"][1]
        self.assertEqual(label["type"], "string")
        self.assertEqual((label["min"], label["max"]), ("1", "c"))

    def test_int_and_float_widen_without_drift(self) -> None:
        report = profile_csv("n\n1\n2.5\n-3\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["columns"][0]["min"], -3.0)
        self.assertEqual(report["anomalies"], [])

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b\n1,2\n3\n\n4,5,6\n")
        ragged = kinds(report, "ragged_row")
        self.assertEqual([item["line"] for item in ragged], [3, 5])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][1]["null_count"], 1)
        self.assertEqual(report["columns"][1]["max"], 5)

    def test_line_numbers_account_for_multiline_fields(self) -> None:
        report = profile_csv('a,b\n1,"two\nlines"\n3\n')
        self.assertEqual([item["line"] for item in kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        duplicates = kinds(report, "duplicate_header")
        self.assertEqual(
            [(item["line"], item["column_index"]) for item in duplicates],
            [(2, 2), (2, 3), (2, 4)],
        )
        self.assertEqual(report["dialect"]["header_line"], 2)
        self.assertEqual([c["max"] for c in report["columns"]], [1, "a", 2, "b", 3])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n")
        high = kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertEqual(high[0]["line"], 1)
        self.assertEqual(high[0]["lines"], [2, 3])
        self.assertEqual(kinds(profile_csv("a,b\n1,\n2,NULL\n3,x\n", null_threshold=0.7), "high_null"), [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-30\n2024-01-15\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        drift = kinds(report, "type_drift")
        self.assertEqual([item["line"] for item in drift], [4])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header"], [])
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["dialect"]["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertIsNone(report["columns"][0]["min"])
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_sniffing(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b", "c"])
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter=",")["header"], ["a|b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2\nz,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual(
            [(item["line"], item["kind"]) for item in report["anomalies"]],
            [
                (1, "duplicate_header"),
                (1, "high_null"),
                (1, "high_null"),
                (3, "ragged_row"),
                (4, "type_drift"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
