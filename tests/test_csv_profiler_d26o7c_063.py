import json
import unittest

from repo_ready.csv_profiler_d26o7c_063 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-02-29,carol\n"
            "1,-2,false,2023-12-01,alice\n"
            "2,10.25,TRUE,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        types = [(column["name"], column["type"]) for column in report["columns"]]
        self.assertEqual(
            types,
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        score = _column(report, "score")
        self.assertEqual((score["min"], score["max"]), (-2.0, 10.25))
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(active["distinct_count"], 3)
        joined = _column(report, "joined")
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-01", "2024-02-29"))
        name = _column(report, "name")
        self.assertEqual((name["min"], name["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_invalid_calendar_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n2023-13-01\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_iso_dates_with_nulls(self) -> None:
        report = profile_csv("when\n2021-05-04\n\n2020-01-01\nNA\n2021-05-04\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["null_count"], 1)
        self.assertEqual(column["null_rate"], 0.25)
        self.assertEqual(column["distinct_count"], 2)
        self.assertEqual((column["min"], column["max"]), ("2020-01-01", "2021-05-04"))

    def test_mixed_types_report_drift_with_line_numbers(self) -> None:
        text = "qty,price\n1,2\n2,2.5\nmany,3\n4,2024-01-01\n"
        report = profile_csv(text)
        qty, price = report["columns"]
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (2.0, 3.0))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": "qty",
                    "index": 0,
                    "expected": "int",
                    "actual": "string",
                    "value": "many",
                },
                {
                    "line": 5,
                    "column": "price",
                    "index": 1,
                    "expected": "float",
                    "actual": "iso_date",
                    "value": "2024-01-01",
                },
            ],
        )

    def test_tied_types_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\ntrue\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_are_reported_and_excluded(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["profiled_row_count"], 2)
        self.assertEqual(_column(report, "a")["max"], 10)

    def test_line_numbers_account_for_multiline_fields(self) -> None:
        text = 'note,n\n"two\nlines",1\nshort\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["dialect"]["header_line"], 2)
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"name": "id", "line": 2, "indices": [0, 2]},
                {"name": "name", "line": 2, "indices": [1, 3]},
            ],
        )
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,null\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": "b", "index": 1, "null_rate": 0.666667, "lines": [2, 3]}],
        )
        relaxed = profile_csv(text, high_null_threshold=0.7)
        self.assertEqual(relaxed["anomalies"]["high_null_columns"], [])

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


class TestDialectAndReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["dialect"]["header_line"])
            self.assertTrue(all(not entries for entries in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        summary = [
            (column["name"], column["type"], column["null_rate"], column["min"])
            for column in report["columns"]
        ]
        self.assertEqual(summary, [("a", "string", 0.0, None), ("b", "string", 0.0, None)])
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_detects_delimiter(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv('"x;y",z\n1,2\n')["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a|b\n", delimiter=",")["columns"][0]["name"], "a|b")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,x,2020-01-01\n2,,bad\n3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual([column["name"] for column in profile_csv(text)["columns"]], ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
