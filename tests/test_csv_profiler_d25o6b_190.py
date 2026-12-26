import json
import unittest

from repo_ready.csv_profiler_d25o6b_190 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report: dict, kind: str) -> list[dict]:
    return [issue for issue in report["anomalies"] if issue["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,day,label\n"
            "3,1.5,true,2024-03-01,beta\n"
            "1,2,no,2023-12-31,alpha\n"
            "2,-0.25,Yes,2024-01-15,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("day", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-0.25, 2.0))
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        label = _column(report, "label")
        self.assertEqual((label["min"], label["max"]), ("alpha", "gamma"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_are_validated(self) -> None:
        report = profile_csv("day\n2024-02-29\n2024-01-01\n2023-02-30\n")
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2024-01-01", "2024-02-29"))
        self.assertEqual(
            _kinds(report, "type_drift"),
            [
                {
                    "kind": "type_drift",
                    "line": 4,
                    "position": 1,
                    "column": "day",
                    "value": "2023-02-30",
                    "expected": "iso_date",
                    "found": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,code\n1,a\n2,b\noops,c\n4,7\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "int")
        self.assertEqual((qty["min"], qty["max"]), (1, 4))
        self.assertEqual(qty["distinct_count"], 4)
        self.assertEqual(
            [(i["line"], i["column"], i["found"]) for i in _kinds(report, "type_drift")],
            [(4, "qty", "string"), (5, "code", "int")],
        )

    def test_null_rates_distinct_counts_and_high_null(self) -> None:
        text = "a,b\n1,\n1,NULL\n2,n/a\n,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            _kinds(report, "high_null"),
            [{"kind": "high_null", "line": None, "position": 2, "column": "b", "null_rate": 0.75}],
        )
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        column = profile_csv("a,b\n1,\n2,\n")["columns"][1]
        self.assertEqual((column["type"], column["min"], column["max"]), ("string", None, None))


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_use_source_line_numbers(self) -> None:
        text = 'a,b\n1,2\n\n3\n"multi\nline",5,6\n7,8\n'
        report = profile_csv(text)
        self.assertEqual(
            _kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 4, "expected_fields": 2, "actual_fields": 1},
                {"kind": "ragged_row", "line": 5, "expected_fields": 2, "actual_fields": 3},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "b")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            _kinds(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 2, "column": "id", "positions": [1, 3, 5]},
                {"kind": "duplicate_header", "line": 2, "column": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_anomaly_order(self) -> None:
        report = profile_csv("x,x\n1,\nz,\n5,,9\n")
        self.assertEqual(
            [(i["kind"], i["line"]) for i in report["anomalies"]],
            [
                ("duplicate_header", 1),
                ("type_drift", 3),
                ("ragged_row", 4),
                ("high_null", None),
            ],
        )


class TestDialectAndEdges(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                self.assertEqual(
                    profile_csv(text),
                    {
                        "dialect": {"delimiter": ","},
                        "header_line": None,
                        "row_count": 0,
                        "columns": [],
                        "anomalies": [],
                    },
                )

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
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
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_and_accepts_delimiters(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        forced = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual([c["type"] for c in forced["columns"]], ["int", "int"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,2024-01-01,x\n2.5,bad,\n,2024-05-05,y,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"]
        )


if __name__ == "__main__":
    unittest.main()
