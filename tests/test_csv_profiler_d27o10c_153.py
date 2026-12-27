import json
import unittest

from repo_ready.csv_profiler_d27o10c_153 import infer_value_type, profile_csv


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-3.5e2"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("2023-02-29"), "string")
        self.assertEqual(infer_value_type("inf"), "string")
        self.assertEqual(infer_value_type("1_000"), "string")


class TestProfileColumns(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = "id,score,active,label\n1,2.5,true,b\n2,3,false,a\n3,,yes,c\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "score", "active", "label"])
        by_name = {c["name"]: c for c in report["columns"]}
        self.assertEqual(
            by_name["id"],
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        self.assertEqual(by_name["score"]["type"], "float")
        self.assertEqual((by_name["score"]["min"], by_name["score"]["max"]), (2.5, 3.0))
        self.assertEqual(by_name["score"]["null_rate"], round(1 / 3, 6))
        self.assertEqual(by_name["active"]["type"], "bool")
        self.assertEqual((by_name["active"]["min"], by_name["active"]["max"]), (False, True))
        self.assertEqual((by_name["label"]["min"], by_name["label"]["max"]), ("a", "c"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-03-01\n"
        (column,) = profile_csv(text)["columns"]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["distinct_count"], 2)
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])


class TestAnomalies(unittest.TestCase):
    def test_type_drift_line_numbers(self) -> None:
        text = "n,when\n1,2024-01-01\noops,2024-01-02\n3,soon\n"
        drift = kinds(profile_csv(text), "type_drift")
        self.assertEqual(
            [(d["line"], d["column"], d["expected"], d["actual"], d["value"]) for d in drift],
            [(3, "n", "int", "string", "oops"), (4, "when", "iso_date", "string", "soon")],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            kinds(report, "ragged_row"),
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'id,note\n1,"two\nlines"\nx,ok\n'
        (drift,) = kinds(profile_csv(text), "type_drift")
        self.assertEqual(drift["line"], 4)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            kinds(report, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 2, "name": "id", "columns": [0, 2]}],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        (high,) = kinds(profile_csv(text), "high_null")
        self.assertEqual((high["column"], high["null_rate"], high["lines"]), ("b", 0.666667, [2, 3]))
        self.assertEqual(kinds(profile_csv(text, null_threshold=0.7), "high_null"), [])


class TestReportShape(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual([c["min"] for c in report["columns"]], [None, None])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x\n,y,2024-01-01,z\nfoo,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        anomalies = profile_csv(text)["anomalies"]
        lines = [item["line"] for item in anomalies if item["line"] is not None]
        self.assertEqual(lines, sorted(lines))
        self.assertEqual(anomalies[-1]["kind"], "high_null")


if __name__ == "__main__":
    unittest.main()
