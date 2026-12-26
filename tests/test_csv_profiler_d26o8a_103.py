import json
import unittest

from repo_ready.csv_profiler_d26o8a_103 import profile_csv


def column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestProfileTypes(unittest.TestCase):
    def test_mixed_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,label\n"
            "1,1.5,true,2024-01-02,alpha\n"
            "2,2.25,no,2023-12-31,beta\n"
            "3,3,yes,2024-06-01,gamma\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "label"])
        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual(column(report, "price")["type"], "float")
        self.assertEqual((column(report, "price")["min"], column(report, "price")["max"]), (1.5, 3.0))
        self.assertEqual(column(report, "active")["type"], "bool")
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "joined")["type"], "iso_date")
        self.assertEqual(
            (column(report, "joined")["min"], column(report, "joined")["max"]),
            ("2023-12-31", "2024-06-01"),
        )
        self.assertEqual(column(report, "label")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_null_rate_and_distinct_count(self) -> None:
        text = "a,b\n1,x\n,x\n2,\n,y\n"
        report = profile_csv(text)
        a = column(report, "a")
        self.assertEqual(a["null_count"], 2)
        self.assertEqual(a["null_rate"], 0.5)
        self.assertEqual(a["distinct_count"], 2)
        self.assertEqual(a["type"], "int")
        b = column(report, "b")
        self.assertEqual(b["null_count"], 1)
        self.assertEqual(b["null_rate"], 0.25)
        self.assertEqual(b["distinct_count"], 2)

    def test_zero_one_column_is_int(self) -> None:
        report = profile_csv("flag\n0\n1\n1\n")
        self.assertEqual(column(report, "flag")["type"], "int")

    def test_iso_date_rejects_impossible_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2024-02-30\n2024-03-01\n2024-04-01\n2024-05-01\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(3, "2024-02-30")])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n10,11,12\n"
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 2)
        self.assertEqual(column(report, "a")["max"], 10)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("x,y,x\n1,2,3\n")
        self.assertEqual(
            report["anomalies"],
            [{"kind": "duplicate_header", "line": 1, "column": "x", "index": 2, "first_index": 0}],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y", "x"])

    def test_type_drift_lines(self) -> None:
        text = "n\n1\n2\n3\n4\nfive\n6\n7\n8\n9\n10\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(
            [a for a in report["anomalies"] if a["kind"] == "type_drift"],
            [{"kind": "type_drift", "line": 6, "column": "n", "value": "five", "expected": "int"}],
        )

    def test_high_null_column(self) -> None:
        report = profile_csv("a,b\n,1\n,2\nx,\n")
        self.assertEqual(
            [a for a in report["anomalies"] if a["kind"] == "high_null_column"],
            [{"kind": "high_null_column", "line": 1, "column": "a", "null_rate": 0.6667}],
        )

    def test_anomalies_sorted_by_line(self) -> None:
        report = profile_csv("a,a\n1,2\n3\n")
        lines = [a["line"] for a in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))


class TestEdgeCases(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = profile_csv("")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(report["columns"], [])
        self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["min"], None)

    def test_blank_lines_are_skipped(self) -> None:
        report = profile_csv("a\n\n1\n\n2\n")
        self.assertEqual(report["row_count"], 2)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            profile_csv(None)  # type: ignore[arg-type]

    def test_output_is_json_serialisable_and_deterministic(self) -> None:
        text = "a,b\n1,x\n2,y\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(profile_csv(text), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
