import json
import unittest

from repo_ready.csv_profiler_m23_a09 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_kind_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "3,1.5,true,2024-02-29,beta\n"
            "1,2,FALSE,2023-12-31,alpha\n"
            "2,-0.25,true,2024-01-15,beta\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("label", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(_column(report, "price")["min"], -0.25)
        self.assertEqual(_column(report, "price")["max"], 2.0)
        self.assertEqual(_column(report, "active")["min"], False)
        self.assertEqual(_column(report, "active")["max"], True)
        self.assertEqual(_column(report, "label")["distinct_count"], 2)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_iso_dates_bounds_and_invalid_dates(self) -> None:
        text = "day\n2024-03-01\n2023-01-31\n2024-02-30\n2024-12-25\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-31", "2024-12-25"))
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {
                    "line": 4,
                    "position": 1,
                    "column": "day",
                    "value": "2024-02-30",
                    "expected": "iso_date",
                    "actual": "string",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,note\n1,a\n2,b\nmany,c\n4,7\n5,d\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(_column(report, "qty")["max"], 5)
        self.assertEqual(_column(report, "note")["type"], "string")
        self.assertEqual(
            [(d["line"], d["column"], d["actual"]) for d in report["anomalies"]["type_drift"]],
            [(4, "qty", "string"), (5, "note", "int")],
        )

    def test_int_and_float_mix_is_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3e2\n")
        x = _column(report, "x")
        self.assertEqual(x["type"], "float")
        self.assertEqual((x["min"], x["max"]), (1.0, 300.0))
        self.assertEqual(report["anomalies"]["type_drift"], [])


class TestNulls(unittest.TestCase):
    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n,null\n4,x\n"
        report = profile_csv(text, high_null_threshold=0.5)
        a, b = _column(report, "a"), _column(report, "b")
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"position": 2, "column": "b", "null_rate": 0.75, "null_lines": [2, 3, 4]}],
        )

    def test_all_null_column_is_string_without_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = _column(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["distinct_count"]), ("string", None, None, 0))


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(
            report["anomalies"]["ragged_rows"],
            [
                {"line": 3, "expected_fields": 3, "actual_fields": 2},
                {"line": 5, "expected_fields": 3, "actual_fields": 4},
            ],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_multiline_fields(self) -> None:
        text = 'a,b\n1,"multi\nline"\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([r["line"] for r in report["anomalies"]["ragged_rows"]], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 2, "name": "id", "positions": [1, 3]},
                {"line": 2, "name": "name", "positions": [2, 4]},
            ],
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(not items for items in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(c["name"], c["null_rate"], c["min"]) for c in report["columns"]],
            [("a", 0.0, None), ("b", 0.0, None)],
        )
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "z,a,m\n1,2024-01-01,true\nx,,1.5\n3,2024-01-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"]
        )


if __name__ == "__main__":
    unittest.main()
