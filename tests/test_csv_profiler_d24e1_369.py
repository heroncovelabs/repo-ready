import json
import unittest

from repo_ready.csv_profiler_d24e1_369 import classify_value, profile_csv


def issues_of(report: dict, kind: str) -> list[dict]:
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class ClassifyValueTest(unittest.TestCase):
    def test_kinds(self) -> None:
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
            "2024-1-01": "string",
            "nan": "string",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)

    def test_nulls(self) -> None:
        for value in ("", "NULL", "None", "na", "N/A"):
            with self.subTest(value=value):
                self.assertIsNone(classify_value(value))


class ProfileCsvTest(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-15,bob\n"
            "2,10,false,2023-12-31,alice\n"
            "3,,yes,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ","})
        self.assertEqual(report["header_line"], 1)
        self.assertEqual(report["row_count"], 3)
        self.assertTrue(report["ok"])
        columns = {column["name"]: column for column in report["columns"]}
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3, 4])

        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (9.5, 10.0))
        self.assertEqual(columns["price"]["null_count"], 1)
        self.assertEqual(columns["price"]["null_rate"], 0.333333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["name"]["type"], "string")
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "bob"))

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-11-30\n2024-02-29\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-11-30", "2024-03-01"))
        self.assertEqual(column["distinct_count"], 3)

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty\n1\n2\nabc\n\n4\n2024-01-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "int")
        self.assertEqual((column["min"], column["max"]), (1, 4))
        drift = issues_of(report, "type_drift")
        self.assertEqual([(issue["line"], issue["column_index"]) for issue in drift], [(4, 0), (7, 0)])
        self.assertIn("'abc' is string", drift[0]["message"])
        self.assertFalse(report["ok"])

    def test_ints_widen_to_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "float")
        self.assertEqual((column["min"], column["max"]), (1.0, 3.0))
        self.assertEqual(report["issues"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = issues_of(report, "ragged_row")
        self.assertEqual([issue["line"] for issue in ragged], [3, 4])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, got 2")
        self.assertEqual(ragged[1]["message"], "expected 3 fields, got 4")
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual(report["columns"][2]["max"], 8)

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'a,b\n1,"two\nlines"\n3\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([issue["line"] for issue in issues_of(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name\n1,a,2,b\n")
        duplicates = issues_of(report, "duplicate_header")
        self.assertEqual([(issue["line"], issue["column_index"]) for issue in duplicates], [(1, 2), (1, 3)])
        self.assertEqual(duplicates[0]["message"], "duplicate header 'id' (first at column 0)")
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "name", "id", "name"])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        high_null = issues_of(report, "high_null")
        self.assertEqual([(issue["line"], issue["column_index"]) for issue in high_null], [(1, 1)])
        self.assertEqual(report["columns"][1]["null_rate"], 0.666667)
        self.assertEqual(issues_of(profile_csv(text, null_threshold=0.7), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertIsNone(report["header_line"])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertTrue(report["ok"])

    def test_header_only(self) -> None:
        report = profile_csv("\na,b\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([column["type"] for column in report["columns"]], ["string", "string"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["issues"], [])

    def test_sniffs_and_accepts_delimiter(self) -> None:
        text = "a;b\n1;x\n2;y\n"
        self.assertEqual(profile_csv(text)["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv(text, delimiter=",")["columns"][0]["name"], "a;b")

    def test_rejects_bad_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,,nope\n3\n"
        first = profile_csv(text)
        second = profile_csv(text)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)
        lines = [(issue["line"], issue["kind"]) for issue in first["issues"]]
        self.assertEqual(lines, sorted(lines, key=lambda item: item[0]))


if __name__ == "__main__":
    unittest.main()
