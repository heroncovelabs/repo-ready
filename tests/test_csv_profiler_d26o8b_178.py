import json
import unittest

from repo_ready.csv_profiler_d26o8b_178 import classify_value, profile_csv


def kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_value_types(self) -> None:
        cases = {
            "": "null",
            " NULL ": "null",
            "n/a": "null",
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            "True": "bool",
            "no": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "inf": "string",
            "hello": "string",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(classify_value(raw), expected)


class ProfileCsvTestCase(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header_line"], 1)
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,false,2023-12-31,alice\n"
            "2,,yes,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (1.5, 2.0))
        self.assertEqual(columns["price"]["null_count"], 1)
        self.assertEqual(columns["price"]["null_rate"], 0.333333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["joined"]["type"], "iso_date")
        self.assertEqual(columns["joined"]["min"], "2023-12-31")
        self.assertEqual(columns["joined"]["max"], "2024-03-01")
        self.assertEqual(columns["name"]["type"], "string")
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,when\n1,2024-01-01\n2,2024-01-02\nmany,2024-13-01\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][0]["max"], 4)
        self.assertEqual(report["columns"][1]["type"], "iso_date")
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["column"], a["actual"], a["value"]) for a in drift],
            [(4, 0, "string", "many"), (4, 1, "string", "2024-13-01")],
        )

    def test_ints_in_float_column_do_not_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected"], a["actual"]) for a in ragged],
            [(3, 3, 2), (5, 3, 4)],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'a,b\n1,"multi\nline"\n2\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name\n1,a,2,b\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"], a["name"], a["first_column"]) for a in dupes],
            [(1, 2, "id", 0), (1, 3, "name", 1)],
        )
        self.assertEqual(len(report["columns"]), 4)

    def test_header_after_leading_blank_lines(self) -> None:
        report = profile_csv("\n\nk,k\n1,2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(kinds(report, "duplicate_header")[0]["line"], 3)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        high = kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], 1)
        self.assertEqual(high[0]["null_rate"], 0.666667)
        self.assertEqual(high[0]["null_lines"], [2, 3])
        self.assertEqual(kinds(profile_csv(text, high_null_threshold=0.9), "high_null"), [])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        column = profile_csv("a\n\nNA\n,\n", delimiter=",")["columns"][0]
        self.assertEqual(column["type"], "string")
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])

    def test_delimiter_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,2024-01-01\nx,3\n4,5,6\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
