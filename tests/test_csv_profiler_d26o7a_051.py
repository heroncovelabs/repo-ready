import json
import unittest

from repo_ready.csv_profiler_d26o7a_051 import classify_value, profile_csv


def _column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["columns"], [])
            self.assertEqual(
                report["anomalies"],
                {
                    "duplicate_headers": [],
                    "ragged_rows": [],
                    "high_null_columns": [],
                    "type_drift": [],
                },
            )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertIsNone(report["columns"][0]["inferred_type"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_type_inference_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-15,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,TRUE,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["dialect"], {"delimiter": ",", "quotechar": '"'})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(col["name"], col["inferred_type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual(
            _column(report, "id"),
            {
                "index": 1,
                "name": "id",
                "inferred_type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        joined = _column(report, "joined")
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-31", "2024-03-01"))
        name = _column(report, "name")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,when\n1,2024-01-01\n2,2024-01-02\nmany,yesterday\n4,2024-01-04\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["inferred_type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(qty["distinct_count"], 4)
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "qty",
                    "column_index": 1,
                    "expected": "int",
                    "actual": "string",
                    "value": "many",
                },
                {
                    "line": 4,
                    "column": "when",
                    "column_index": 2,
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "yesterday",
                },
            ],
        )

    def test_string_column_never_drifts(self) -> None:
        report = profile_csv("code\nabc\nxyz\n7\n")
        self.assertEqual(_column(report, "code")["inferred_type"], "string")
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
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_uses_start_line(self) -> None:
        text = 'id,note\n1,"first\nsecond"\n2\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [{"line": 4, "expected": 2, "actual": 1}],
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "column_indexes": [1, 3]},
                {"name": "name", "line": 2, "column_indexes": [2, 4]},
            ],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "column_index": 2, "null_rate": 0.75}],
        )
        report = profile_csv(text, high_null_threshold=0.8)
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "\N{ZERO WIDTH NO-BREAK SPACE}d,n\n2024-01-01,1\r\nbad,2.5\r\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual(report["columns"][0]["name"], "d")
        self.assertEqual(report["columns"][1]["inferred_type"], "float")


if __name__ == "__main__":
    unittest.main()
