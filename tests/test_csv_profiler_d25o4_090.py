import json
import unittest

from repo_ready.csv_profiler_d25o4_090 import classify_value, detect_delimiter, profile_csv


def kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": "null",
            " NA ": "null",
            "null": "null",
            "42": "int",
            "-7": "int",
            "3.5": "float",
            ".5": "float",
            "1e3": "float",
            "nan": "string",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-01": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class ProfileCsvTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-15,bob\n"
            "2,10,false,2023-12-01,alice\n"
            "3,,TRUE,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        by_name = {c["name"]: c for c in report["columns"]}

        self.assertEqual(by_name["id"]["type"], "int")
        self.assertEqual((by_name["id"]["min"], by_name["id"]["max"]), (1, 3))

        price = by_name["price"]
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        self.assertEqual(price["type_counts"], {"float": 1, "int": 1})

        self.assertEqual(by_name["active"]["type"], "bool")
        self.assertEqual((by_name["active"]["min"], by_name["active"]["max"]), (False, True))

        self.assertEqual(by_name["name"]["type"], "string")
        self.assertEqual(by_name["name"]["distinct_count"], 2)
        self.assertEqual((by_name["name"]["min"], by_name["name"]["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-02-29\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(column["distinct_count"], 3)

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty\n1\n2\nabc\n3\n2024-01-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["type_counts"], {"int": 3, "iso_date": 1, "string": 1})
        drift = kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["found"], a["value"]) for a in drift], [(4, "string", "abc"), (6, "iso_date", "2024-01-01")])
        self.assertTrue(all(a["expected"] == "int" for a in drift))

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "found": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "found": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'id,note\n1,"two\nlines"\nx,ok\n'
        drift = kinds(profile_csv(text), "type_drift")
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(4, "x")])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id\n1,a,2\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 2, "column": "id", "column_index": 0, "column_indices": [0, 2]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report, "high_null"),
            [{"kind": "high_null", "line": 1, "column": "b", "column_index": 1, "null_rate": 0.666667}],
        )
        self.assertEqual(kinds(profile_csv(text, high_null_threshold=0.9), "high_null"), [])
        with self.assertRaises(ValueError):
            profile_csv(text, high_null_threshold=1.5)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        column = report["columns"][0]
        self.assertEqual((column["type"], column["null_rate"], column["min"]), ("string", 0.0, None))
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c\n1;2;3\n"), ";")
        self.assertEqual(detect_delimiter("a\tb\n"), "\t")
        self.assertEqual(detect_delimiter("single\n"), ",")
        report = profile_csv("a|b\n1|x\n")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual(report["columns"][0]["type"], "int")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\r\n1,2,3\r\n4,5\r\nz,6,\r\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [a["line"] for a in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
