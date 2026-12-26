import json
import unittest

from repo_ready.csv_profiler_d26o8b_151 import profile_csv

PROFILE_KEYS = {
    "index",
    "name",
    "type",
    "count",
    "null_count",
    "null_rate",
    "distinct_count",
    "min",
    "max",
}


def kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TypeInferenceTestCase(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,carol\n"
            "1,2,no,2023-12-31,alice\n"
            "2,-0.25,YES,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        columns = {col["name"]: col for col in report["columns"]}
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(set(columns["id"]), PROFILE_KEYS)
        self.assertEqual(
            {name: col["type"] for name, col in columns.items()},
            {
                "id": "int",
                "price": "float",
                "active": "bool",
                "joined": "iso_date",
                "name": "string",
            },
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-0.25, 2.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(
            (columns["joined"]["min"], columns["joined"]["max"]),
            ("2023-12-31", "2024-02-29"),
        )
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_date_is_string_and_drifts(self) -> None:
        text = "day\n2024-01-01\n2024-01-02\n2023-02-30\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(
            [(a["line"], a["column"]) for a in kinds(report, "type_drift")],
            [(4, "day")],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,code\n1,a\n2,b\nmany,c\n4,7\n"
        report = profile_csv(text)
        qty, code = report["columns"]
        self.assertEqual(qty["type"], "string")
        self.assertEqual(code["type"], "string")
        self.assertEqual(qty["min"], "1")
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["column"]) for a in drift],
            [(4, "qty"), (5, "code")],
        )
        self.assertIn("mostly int", drift[0]["message"])

    def test_int_and_float_widen_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n-3\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "float")
        self.assertEqual((column["min"], column["max"]), (-3.0, 2.5))
        self.assertEqual(report["anomalies"], [])

    def test_nulls_and_distinct_counts(self) -> None:
        text = "a,b\n1,\n1,NULL\n2,n/a\n,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["count"], a["null_count"], a["null_rate"]), (3, 1, 0.25))
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual((b["count"], b["null_count"], b["null_rate"]), (1, 3, 0.75))
        self.assertEqual(
            kinds(report, "high_null"),
            [
                {
                    "kind": "high_null",
                    "line": None,
                    "column": "b",
                    "message": "null rate 0.75 is at or above threshold 0.5",
                }
            ],
        )
        self.assertEqual(kinds(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_all_null_column(self) -> None:
        column = profile_csv("a,b\n1,\n2,\n")["columns"][1]
        self.assertEqual(column["type"], "string")
        self.assertEqual((column["min"], column["max"]), (None, None))
        self.assertEqual(column["null_rate"], 1.0)

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class AnomalyTestCase(unittest.TestCase):
    def test_ragged_rows_use_physical_lines(self) -> None:
        text = 'a,b\n1,2\n\n3\n"multi\nline",4\n5,6,7\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            [(a["line"], a["message"]) for a in kinds(report, "ragged_row")],
            [(4, "expected 2 fields, found 1"), (7, "expected 2 fields, found 3")],
        )
        b = report["columns"][1]
        self.assertEqual((b["null_count"], b["max"]), (1, 6))

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"]) for a in dupes],
            [(2, "id"), (2, "name"), (2, "id")],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(report["columns"][2]["max"], 2)

    def test_anomalies_sorted_by_line_then_column(self) -> None:
        text = "a,a\nx,1\n2\n,\n,\n"
        report = profile_csv(text)
        self.assertEqual(
            [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]],
            [
                ("duplicate_header", 1, "a"),
                ("ragged_row", 3, None),
                ("type_drift", 3, "a"),
                ("high_null", None, "a"),
                ("high_null", None, "a"),
            ],
        )


class EdgeCaseTestCase(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["header"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["null_rate"] for col in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_and_overrides_delimiter(self) -> None:
        text = "a;b\n1;2\n3;4\n"
        self.assertEqual(profile_csv(text)["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv(text)["columns"][1]["max"], 4)
        forced = profile_csv(text, delimiter=",")
        self.assertEqual(forced["header"], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-05-01\n2\nz,,2024-05-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
