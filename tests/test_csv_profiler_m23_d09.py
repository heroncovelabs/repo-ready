import json
import unittest

from repo_ready.csv_profiler_m23_d09 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _issues(report: dict, kind: str) -> list[dict]:
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,2,False,2023-12-31,alice\n"
            "2,-0.25,TRUE,2024-01-15,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual((_column(report, "price")["min"], _column(report, "price")["max"]), (-0.25, 2.0))
        self.assertEqual((_column(report, "active")["min"], _column(report, "active")["max"]), (False, True))
        self.assertEqual(
            (_column(report, "joined")["min"], _column(report, "joined")["max"]),
            ("2023-12-31", "2024-02-29"),
        )
        self.assertEqual((_column(report, "name")["min"], _column(report, "name")["max"]), ("alice", "carol"))
        self.assertEqual(report["issues"], [])

    def test_invalid_iso_date_is_drift(self) -> None:
        text = "day\n2024-01-01\n2023-02-29\n2024-03-01\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "day")["type"], "iso_date")
        self.assertEqual(
            _issues(report, "type_drift"),
            [{
                "kind": "type_drift",
                "line": 3,
                "position": 1,
                "name": "day",
                "expected": "iso_date",
                "actual": "string",
                "value": "2023-02-29",
            }],
        )

    def test_null_rate_and_distinct_count(self) -> None:
        text = "a,b\n1,x\n1,\nNA,x\nnull,y\n"
        report = profile_csv(text, null_threshold=0.75)
        a = _column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (2, 0.5, 1))
        b = _column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (1, 0.25, 2))
        self.assertEqual(_issues(report, "high_null"), [])


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2.5,b\noops,c\n4,d\nTrue,e\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "qty")["type"], "float")
        self.assertEqual((_column(report, "qty")["min"], _column(report, "qty")["max"]), (1.0, 4.0))
        drift = _issues(report, "type_drift")
        self.assertEqual([(i["line"], i["actual"], i["value"]) for i in drift], [(4, "string", "oops"), (6, "bool", "True")])

    def test_ragged_rows_use_physical_start_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        ragged = _issues(report, "ragged_row")
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 4, "expected": 3, "actual": 2},
                {"kind": "ragged_row", "line": 5, "expected": 3, "actual": 4},
            ],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        text = "id, name ,id,name\n1,a,2,b\n"
        report = profile_csv(text)
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4])
        self.assertEqual(
            _issues(report, "duplicate_header"),
            [
                {"kind": "duplicate_header", "line": 1, "position": 3, "name": "id", "first_position": 1},
                {"kind": "duplicate_header", "line": 1, "position": 4, "name": "name", "first_position": 2},
            ],
        )

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(
            _issues(report, "high_null"),
            [{"kind": "high_null", "line": None, "position": 2, "name": "b", "null_rate": 0.666667}],
        )

    def test_header_line_after_leading_blank_lines(self) -> None:
        report = profile_csv("\n\nx\n1\nfoo\n2\n")
        self.assertEqual(report["header_line"], 3)
        self.assertEqual([i["line"] for i in _issues(report, "type_drift")], [5])

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class TestEmptyAndDialect(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["issues"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {
                "position": 1,
                "name": "a",
                "type": None,
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 0,
                "min": None,
                "max": None,
            },
        )
        self.assertEqual(report["issues"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2024-05-06\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "iso_date"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "k,k,v\n1,2\nx,y,z\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [issue["line"] for issue in profile_csv(text)["issues"]]
        self.assertEqual(lines, sorted(lines, key=lambda line: (line is None, line or 0)))


if __name__ == "__main__":
    unittest.main()
