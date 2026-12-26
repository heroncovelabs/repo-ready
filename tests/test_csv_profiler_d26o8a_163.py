import json
import unittest

from repo_ready.csv_profiler_d26o8a_163 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


class ClassifyValueTestCase(unittest.TestCase):
    def test_types(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "20240101": "int",
            "hello": "string",
            "nan": "string",
            "1e400": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)

    def test_nulls(self) -> None:
        for value in ("", "  ", "NULL", "None", "NA", "n/a"):
            with self.subTest(value=value):
                self.assertIsNone(classify_value(value))


class ProfileCsvTestCase(unittest.TestCase):
    def test_infers_column_profiles(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,true,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["dialect"]["delimiter"], ",")
        self.assertEqual(
            [col["name"] for col in report["columns"]],
            ["id", "price", "active", "joined", "name"],
        )
        self.assertEqual(
            column(report, "id"),
            {
                "position": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        active = column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-02-29\n2021-07-04\n2030-01-01\n2021-13-01\n"
        report = profile_csv(text)
        when = column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2021-07-04", "2030-01-01"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 5,
                    "column": "when",
                    "position": 1,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2021-13-01",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "a,b\n1,x\n2,y\noops,z\n4,2024-01-01\n5.5,w\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "a")["type"], "float")
        self.assertEqual(column(report, "a")["max"], 5.5)
        self.assertEqual(column(report, "b")["type"], "string")
        drift = report["anomalies"]["type_drift"]
        self.assertEqual(
            [(item["line"], item["column"], item["actual"]) for item in drift],
            [(4, "a", "string")],
        )

    def test_tie_resolves_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_quoted_newlines(self) -> None:
        text = 'id,note\n1,"multi\nline"\n2,ok,extra\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 3}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 1, "positions": [1, 3]},
                {"name": "name", "line": 1, "positions": [2, 4]},
            ],
        )
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n4,\n"
        report = profile_csv(text, null_threshold=0.5)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "position": 2, "null_rate": 0.75}],
        )
        self.assertEqual(profile_csv(text, null_threshold=0.8)["anomalies"]["high_null_columns"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["dialect"]["header_line"], None)
                self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {
                "position": 1,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_and_accepts_delimiter(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"]["delimiter"], ";")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,y,x\n1,2024-01-01,a\n,b\n3,c,d,e\n"
        first = json.dumps(profile_csv(text))
        second = json.dumps(profile_csv(text))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
