import json
import unittest

from repo_ready.csv_profiler_d24e1_357 import profile_csv


def _issues(report, kind):
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types_per_column(self) -> None:
        text = (
            "id,price,active,label\n"
            "1,2.5,true,b\n"
            "2,3,FALSE,a\n"
            "3,-1e2,true,c\n"
        )
        columns = profile_csv(text)["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "price", "active", "label"])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "string"])
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-100.0, 3.0))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("a", "c"))
        self.assertEqual(columns[1]["type_counts"], {"int": 1, "float": 2})
        self.assertEqual(columns[2]["distinct_count"], 2)

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-03-01\n2024-02-30\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(column["distinct_count"], 3)
        drift = _issues(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 5)
        self.assertEqual(drift[0]["actual"], "string")

    def test_null_rates_and_tokens(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,x\n"
        columns = profile_csv(text)["columns"]
        self.assertEqual((columns[0]["null_count"], columns[0]["null_rate"]), (1, 0.25))
        self.assertEqual((columns[1]["null_count"], columns[1]["null_rate"]), (3, 0.75))
        self.assertEqual(columns[1]["distinct_count"], 1)


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _issues(report, "ragged_row")
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id, name ,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            _issues(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "name": "id", "columns": [0, 2]},
                {"kind": "duplicate_header", "line": 1, "name": "name", "columns": [1, 3]},
            ],
        )

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        issues = _issues(profile_csv(text), "high_null_column")
        self.assertEqual(
            issues,
            [{"kind": "high_null_column", "column": 1, "name": "b", "null_rate": 0.6667, "lines": [2, 3]}],
        )
        self.assertEqual(_issues(profile_csv(text, high_null_threshold=0.7), "high_null_column"), [])

    def test_type_drift_line_numbers_with_multiline_field(self) -> None:
        text = 'n,note\n1,"two\nlines"\noops,ok\n3,fine\n'
        report = profile_csv(text)
        self.assertEqual(
            _issues(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "column": 0,
                    "name": "n",
                    "expected": "int",
                    "actual": "string",
                    "value": "oops",
                }
            ],
        )

    def test_issue_order(self) -> None:
        text = "a,a\nx,1\n1,\n2,\n3\n"
        kinds = [(i["kind"], i.get("line")) for i in profile_csv(text)["issues"]]
        self.assertEqual(
            kinds,
            [
                ("duplicate_header", 1),
                ("type_drift", 2),
                ("ragged_row", 5),
                ("high_null_column", None),
            ],
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["issues"], [])
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["issues"], [])

    def test_delimiter_sniffing_and_override(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"], {"delimiter": ";"})
        self.assertEqual(len(profile_csv(text, delimiter=",")["columns"]), 1)

    def test_deterministic_json_serializable(self) -> None:
        text = "id,when,score\n1,2024-01-02,1.5\n2,,x\nz,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
