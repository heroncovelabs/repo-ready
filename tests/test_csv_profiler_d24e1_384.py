import json
import unittest

from repo_ready.csv_profiler_d24e1_384 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def _kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-01-31,carol\n"
            "1,2,no,2023-12-01,alice\n"
            "2,-0.25,Yes,2024-02-29,bob\n"
        )
        report = profile_csv(text)
        types = [(c["name"], c["type"]) for c in report["columns"]]
        self.assertEqual(
            types,
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(
            (_column(report, "price")["min"], _column(report, "price")["max"]), (-0.25, 2.0)
        )
        self.assertEqual(
            (_column(report, "active")["min"], _column(report, "active")["max"]), (False, True)
        )
        self.assertEqual(
            (_column(report, "name")["min"], _column(report, "name")["max"]), ("alice", "carol")
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-11-15\n2024-02-30\n2024-03-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-11-15", "2024-03-01"))
        self.assertEqual(day["distinct_count"], 3)
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["found"], a["value"]) for a in drift],
                         [(4, "string", "2024-02-30")])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,code\n1,a\n2,b\nmany,c\n4.5,d\n,e\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.5))
        self.assertEqual(qty["null_count"], 1)
        self.assertEqual(qty["null_rate"], 0.2)
        self.assertEqual(qty["distinct_count"], 4)
        drift = _kinds(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["column"], "qty")
        self.assertEqual((drift[0]["expected"], drift[0]["found"]), ("float", "string"))

    def test_null_markers_and_high_null(self) -> None:
        text = "a,b\n1,NULL\n2,\n3,n/a\n4,x\n"
        report = profile_csv(text)
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        high = _kinds(report, "high_null")
        self.assertEqual([(a["column"], a["line"], a["null_rate"]) for a in high],
                         [("b", None, 0.75)])
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.8), "high_null"), [])


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([(a["line"], a["expected"], a["found"]) for a in ragged],
                         [(3, 3, 2), (5, 3, 4)])
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'n,note\n1,"two\nlines"\nx,ok\n'
        drift = _kinds(profile_csv(text), "type_drift")
        self.assertEqual([(a["line"], a["value"]) for a in drift], [(4, "x")])

    def test_duplicate_headers(self) -> None:
        text = "\nid,name,id,name,id\n1,a,2,b,3\n"
        report = profile_csv(text)
        dupes = _kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["column"], a["column_index"], a["first_index"]) for a in dupes],
            [(2, "id", 2, 0), (2, "name", 3, 1), (2, "id", 4, 0)],
        )
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            _column(report, "a"),
            {
                "index": 0,
                "name": "a",
                "type": "string",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "id,id,v\n1,2,x\n2,3\nz,4,y,extra\n"
        first = profile_csv(text)
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(profile_csv(text), sort_keys=True))
        self.assertEqual([c["name"] for c in first["columns"]], ["id", "id", "v"])
        self.assertEqual(
            [(a["line"], a["kind"]) for a in first["anomalies"]],
            [(1, "duplicate_header"), (3, "ragged_row"), (4, "ragged_row"), (4, "type_drift")],
        )


if __name__ == "__main__":
    unittest.main()
