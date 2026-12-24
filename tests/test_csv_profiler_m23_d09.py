import json
import unittest

from repo_ready.csv_profiler_m23_d09 import profile_csv


def _column(report, name):
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,city\n"
            "3,1.5,true,2024-02-29,Oslo\n"
            "1,-2,FALSE,2023-12-31,Bergen\n"
            "2,10.25,true,2024-01-15,Oslo\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("city", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(_column(report, "score")["min"], -2.0)
        self.assertEqual(_column(report, "score")["max"], 10.25)
        self.assertEqual(_column(report, "active")["min"], False)
        self.assertEqual(_column(report, "active")["max"], True)
        self.assertEqual(_column(report, "joined")["min"], "2023-12-31")
        self.assertEqual(_column(report, "joined")["max"], "2024-02-29")
        self.assertEqual(_column(report, "city")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n2023-13-01\n")
        self.assertEqual(_column(report, "d")["type"], "string")

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\n1,x\n,NULL\n1,n/a\n2,x\n")
        a = _column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (2, 0.5, 1))

    def test_mixed_types_report_drift_with_line_numbers(self) -> None:
        text = "n,when\n1,2024-01-01\n2.5,2024-01-02\nabc,soon\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "float")
        self.assertEqual(_column(report, "n")["max"], 4.0)
        self.assertEqual(_column(report, "when")["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "column": 0,
                    "name": "n",
                    "value": "abc",
                    "expected": "float",
                    "actual": "string",
                },
                {
                    "line": 4,
                    "column": 1,
                    "name": "when",
                    "value": "soon",
                    "expected": "iso_date",
                    "actual": "string",
                },
            ],
        )


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected": 3, "actual": 2},
                {"line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\n2\n'
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"], [{"line": 4, "expected": 2, "actual": 1}]
        )

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id, name\n1,a,2,b\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "name": "id", "columns": [0, 2]},
                {"line": 1, "name": "name", "columns": [1, 3]},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", high_null_threshold=0.6)
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 1, "name": "b", "null_rate": 0.666667}],
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertIsNone(report["header_line"])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not v for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "index": 0,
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

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "z,a,a\n1,x,2024-01-01\n,y\nfoo,1,2,3\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["z", "a", "a"]
        )


if __name__ == "__main__":
    unittest.main()
