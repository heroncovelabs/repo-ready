import json
import unittest

from repo_ready.csv_profiler_d25o4_063 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,2,FALSE,2023-12-01,alice\n"
            "2,-0.5,true,2024-01-15,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["header"], ["id", "price", "active", "joined", "name"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])
        id_col = _column(report, "id")
        self.assertEqual((id_col["min"], id_col["max"], id_col["distinct_count"]), (1, 3, 3))
        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (-0.5, 2.0))
        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = _column(report, "name")
        self.assertEqual((name["min"], name["max"], name["distinct_count"]), ("alice", "bob", 2))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-01-31\n2024-02-30\n2024-12-31\n"
        report = profile_csv(text)
        when = _column(report, "when")
        self.assertEqual(when["type"], "iso_date")
        self.assertEqual((when["min"], when["max"]), ("2023-01-31", "2024-12-31"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, 1)])
        self.assertIn("'2024-02-30' is string", drift[0]["message"])

    def test_mixed_types_and_type_drift(self) -> None:
        text = "qty,code\n1,a\n2.5,b\nabc,7\n4,c\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.0))
        self.assertEqual(_column(report, "code")["type"], "string")
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, 1)])

    def test_null_rates_and_high_null(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "a")["null_rate"], 0.25)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["type"]), (3, 0.75, "int"))
        high = _kinds(report, "high_null")
        self.assertEqual([(a["line"], a["column"]) for a in high], [(None, 2)])
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        column = profile_csv("x\n\"\"\nnone\n")["columns"][0]
        self.assertEqual((column["type"], column["min"], column["max"]), ("string", None, None))
        self.assertEqual(column["null_rate"], 1.0)


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [4, 5])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(_column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 3)

    def test_multiline_quoted_field_reports_start_line(self) -> None:
        text = 'a,b\n"x\ny",1\nz\n'
        report = profile_csv(text)
        self.assertEqual([a["line"] for a in _kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id, name\n1,a,2,b\n"
        report = profile_csv(text)
        dupes = _kinds(report, "duplicate_header")
        self.assertEqual([(a["line"], a["column"]) for a in dupes], [(2, 1), (2, 2)])
        self.assertIn("[1, 3]", dupes[0]["message"])
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name"])
        self.assertEqual([c["min"] for c in report["columns"]], [1, "a", 2, "b"])


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_sniffing(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["header"], ["a", "b"])
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["header"], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x,2024-01-01\n2\nfoo,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        lines = [(a["line"], a["kind"]) for a in profile_csv(text)["anomalies"]]
        self.assertEqual(
            lines,
            [(1, "duplicate_header"), (3, "ragged_row"), (4, "type_drift"), (None, "high_null"), (None, "high_null")],
        )


if __name__ == "__main__":
    unittest.main()
