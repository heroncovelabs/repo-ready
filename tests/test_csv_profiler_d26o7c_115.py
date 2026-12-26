import json
import unittest

from repo_ready.csv_profiler_d26o7c_115 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def _kinds(report: dict) -> list[tuple[str, int, int | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,2,FALSE,2023-12-31,alice\n"
            "2,-0.5,true,2024-01-15,carol\n"
        )
        report = profile_csv(text)
        types = [(c["name"], c["type"]) for c in report["columns"]]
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
        self.assertEqual(_column(report, "score")["min"], -0.5)
        self.assertEqual(_column(report, "score")["max"], 2.0)
        self.assertEqual(_column(report, "active")["distinct_count"], 2)
        self.assertEqual(_column(report, "name")["min"], "alice")
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_bounds_and_invalid_dates(self) -> None:
        text = "day\n2024-03-01\n2023-11-30\n2024-02-30\n2024-01-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-30", "2024-03-01"))
        self.assertEqual(_kinds(report), [("type_drift", 4, 1)])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,yes\noops,false\n4,true\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "int")
        self.assertEqual(_column(report, "qty")["max"], 4)
        self.assertEqual(_column(report, "flag")["type"], "bool")
        self.assertEqual(_kinds(report), [("type_drift", 3, 2), ("type_drift", 4, 1)])

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(_kinds(report), [("high_null", 1, 2)])
        self.assertEqual(profile_csv(text, null_threshold=0.2)["anomalies"][0]["column"], 1)


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            _kinds(report),
            [("ragged_row", 4, None), ("ragged_row", 5, None), ("type_drift", 5, 1)],
        )
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,x,2\n")
        self.assertEqual(
            _kinds(report), [("duplicate_header", 1, 1), ("duplicate_header", 1, 3)]
        )
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])

    def test_header_after_leading_blank_lines(self) -> None:
        report = profile_csv("\n\nx,x\n1,2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual(_kinds(report), [("duplicate_header", 3, 1), ("duplicate_header", 3, 2)])


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2.5\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float"])
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "b,a,b\n1,2024-01-01,\nx,2024-01-02,3,4\n"
        first = json.dumps(profile_csv(text), allow_nan=False)
        self.assertEqual(first, json.dumps(profile_csv(text), allow_nan=False))
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["b", "a", "b"]
        )

    def test_non_finite_floats_are_strings(self) -> None:
        report = profile_csv("v\nnan\ninf\n1e999\n")
        self.assertEqual(_column(report, "v")["type"], "string")


if __name__ == "__main__":
    unittest.main()
