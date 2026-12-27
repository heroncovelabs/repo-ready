import json
import unittest

from repo_ready.csv_profiler_d27o10c_189 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,city\n"
            "3,1.5,true,2024-02-29,Oslo\n"
            "1,-2,no,2023-12-31,Bergen\n"
            "2,3e2,YES,2024-01-15,Oslo\n"
        )
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["score"]["type"], "float")
        self.assertEqual((columns["score"]["min"], columns["score"]["max"]), (-2.0, 300.0))
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["joined"]["type"], "iso_date")
        self.assertEqual(columns["joined"]["min"], "2023-12-31")
        self.assertEqual(columns["joined"]["max"], "2024-02-29")
        self.assertEqual(columns["city"]["type"], "string")
        self.assertEqual(columns["city"]["distinct_count"], 2)
        self.assertEqual((columns["city"]["min"], columns["city"]["max"]), ("Bergen", "Oslo"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2023-02-30\n2023-13-01\n")
        self.assertEqual(_column(report, "d")["type"], "string")

    def test_null_rates_and_distinct_counts(self) -> None:
        report = profile_csv("a,b\n1,\n1,NULL\n2,n/a\n,x\n")
        a = _column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(
            report["anomalies"]["high_null_columns"],
            [{"column": 2, "name": "b", "null_rate": 0.75}],
        )


class TestMixedTypes(unittest.TestCase):
    def test_type_drift_reports_exact_lines(self) -> None:
        text = "n,when\n1,2024-01-01\n2,soon\nthree,2024-01-03\n4,2024-01-04\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "n")["type"], "int")
        self.assertEqual(_column(report, "n")["max"], 4)
        self.assertEqual(_column(report, "when")["type"], "iso_date")
        self.assertEqual(
            report["anomalies"]["type_drift"],
            [
                {"line": 3, "column": 2, "name": "when", "expected": "iso_date",
                 "actual": "string", "value": "soon"},
                {"line": 4, "column": 1, "name": "n", "expected": "int",
                 "actual": "string", "value": "three"},
            ],
        )

    def test_int_and_float_widen_to_float(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        x = _column(report, "x")
        self.assertEqual((x["type"], x["min"], x["max"]), ("float", 1.0, 3.0))
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_overflowing_float_is_string(self) -> None:
        report = profile_csv("x\n1e999\n2.5\n3.5\n")
        self.assertEqual(_column(report, "x")["max"], 3.5)
        self.assertEqual(report["anomalies"]["type_drift"][0]["value"], "1e999")

    def test_tie_between_types_is_string(self) -> None:
        report = profile_csv("x\n1\ntrue\n")
        self.assertEqual(_column(report, "x")["type"], "string")
        self.assertEqual(report["anomalies"]["type_drift"], [])

    def test_multiline_quoted_field_keeps_physical_line_numbers(self) -> None:
        text = 'id,note\n1,"two\nlines"\n\nx,ok\n2,ok\n'
        drift = profile_csv(text)["anomalies"]["type_drift"]
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(5, "x")])


class TestStructuralAnomalies(unittest.TestCase):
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
        c = _column(report, "c")
        self.assertEqual((c["null_count"], c["max"]), (1, 8))

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(
            report["anomalies"]["duplicate_headers"],
            [
                {"line": 1, "column": 3, "name": "id", "first_column": 1},
                {"line": 1, "column": 4, "name": "name", "first_column": 2},
                {"line": 1, "column": 5, "name": "id", "first_column": 1},
            ],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual([c["max"] for c in report["columns"]], [1, "a", 2, "b", 3])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertTrue(all(v == [] for v in report["anomalies"].values()))

    def test_header_only(self) -> None:
        report = profile_csv("\na,b\n")
        self.assertEqual(report["header_line"], 2)
        a = _column(report, "a")
        self.assertEqual((a["type"], a["null_rate"], a["min"]), ("string", 0.0, None))
        self.assertEqual(report["anomalies"]["high_null_columns"], [])

    def test_delimiter_detection_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        report = profile_csv("a;b\n1;2\n", delimiter=",")
        self.assertEqual([c["name"] for c in report["columns"]], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\r\n1,2024-05-01,x\r\n2,,y\r\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["z", "a", "m"]
        )


if __name__ == "__main__":
    unittest.main()
