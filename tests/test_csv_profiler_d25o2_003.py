import json
import unittest

from repo_ready.csv_profiler_d25o2_003 import profile_csv


def _kinds(report: dict) -> list[tuple[str, int, int | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-01-31,bob\n"
            "1,2,False,2023-12-01,alice\n"
            "2,-0.5e1,true,2024-02-29,carol\n"
        )
        report = profile_csv(text)
        columns = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-5.0, 2.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual((columns["joined"]["min"], columns["joined"]["max"]), ("2023-12-01", "2024-02-29"))
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "carol"))
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-13-01\n")
        self.assertEqual(report["columns"][0]["type"], "string")

    def test_iso_date_drift(self) -> None:
        report = profile_csv("when\n2024-01-01\n2024-01-02\nyesterday\n")
        self.assertEqual(report["columns"][0]["type"], "iso_date")
        self.assertEqual(_kinds(report), [("type_drift", 4, 0)])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n,v\n1,a\n2,b\nx,c\n4,d\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "int")
        self.assertEqual((column["min"], column["max"]), (1, 4))
        self.assertEqual(column["distinct_count"], 4)
        self.assertEqual(_kinds(report), [("type_drift", 4, 0)])

    def test_tie_prefers_string_without_drift(self) -> None:
        report = profile_csv("v\n1\nabc\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])


class TestNulls(unittest.TestCase):
    def test_null_rate_distinct_and_high_null(self) -> None:
        text = "a,b\n1,\n1,NULL\n2,n/a\n3,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_rate"], a["distinct_count"]), (0.0, 3))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (3, 0.75, 1))
        self.assertEqual(_kinds(report), [("high_null", 1, 1)])

    def test_all_null_column(self) -> None:
        report = profile_csv("a\n\"\"\nNA\n")
        column = report["columns"][0]
        self.assertEqual((column["type"], column["min"], column["max"], column["null_rate"]), ("string", None, None, 1.0))


class TestStructure(unittest.TestCase):
    def test_ragged_rows_with_line_numbers(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_kinds(report), [("ragged_row", 4, None), ("ragged_row", 5, None)])
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_multiline_quoted_field_keeps_line_numbers(self) -> None:
        text = 'id,note\n1,"two\nlines"\n2\n'
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("ragged_row", 4, None)])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(
            _kinds(report),
            [("duplicate_header", 1, 2), ("duplicate_header", 1, 3), ("duplicate_header", 1, 4)],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2.5\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,d\n1,x,2024-01-01\nq,y\n2,z,2024-01-03\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        report = json.loads(first)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "id", "d"])
        self.assertEqual(
            _kinds(report),
            [("duplicate_header", 1, 1), ("ragged_row", 3, None), ("type_drift", 3, 0)],
        )


if __name__ == "__main__":
    unittest.main()
