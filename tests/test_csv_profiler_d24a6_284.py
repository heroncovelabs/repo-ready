import json
import unittest

from repo_ready.csv_profiler_d24a6_284 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


def _issues(report: dict, kind: str) -> list[dict]:
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,born,name\n"
            "3,1.5,true,2020-01-31,bob\n"
            "1,2,False,1999-12-01,alice\n"
            "2,-0.25,TRUE,2001-06-15,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("born", "iso_date"),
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
        self.assertEqual(report["issues"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-02-29\n2023-01-01\n2024-12-31\n2023-02-30\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-01", "2024-12-31"))
        drift = _issues(report, "type_drift")
        self.assertEqual([(i["line"], i["column"]) for i in drift], [(5, 0)])
        self.assertIn("string", drift[0]["message"])

    def test_nulls_and_distinct_counts(self) -> None:
        text = "a,b\n1,x\n,x\nNA,y\n1,null\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (2, 0.5, 1))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (1, 0.25, 2))

    def test_all_null_column_is_string_without_bounds(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        b = _column(report, "b")
        self.assertEqual((b["type"], b["min"], b["max"], b["null_rate"]), ("string", None, None, 1.0))


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_type_drift(self) -> None:
        text = "qty,flag\n1,true\n2.5,false\nlots,true\n4,7\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1.0, 4.0))
        self.assertEqual(qty["distinct_count"], 4)
        drift = _issues(report, "type_drift")
        self.assertEqual([(i["line"], i["column"]) for i in drift], [(4, 0), (5, 1)])

    def test_ragged_rows_with_exact_lines(self) -> None:
        text = "a,b,c\n1,2,3\n\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _issues(report, "ragged_row")
        self.assertEqual([i["line"] for i in ragged], [4, 5])
        self.assertEqual(_column(report, "c")["null_count"], 1)
        self.assertEqual(report["row_count"], 3)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'a,b\n"multi\nline",1\nx,2,extra\n'
        report = profile_csv(text)
        self.assertEqual([i["line"] for i in _issues(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        dupes = _issues(report, "duplicate_header")
        self.assertEqual([(i["line"], i["column"]) for i in dupes], [(1, 2), (1, 3), (1, 4)])
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "\na,b\n1,\n2,\n3,x\n"
        report = profile_csv(text, null_rate_threshold=0.6)
        high = _issues(report, "high_null")
        self.assertEqual([(i["line"], i["column"]) for i in high], [(2, 1)])
        self.assertEqual(report["header_line"], 2)

    def test_issues_sorted_by_line_kind_and_column(self) -> None:
        text = "a,a\n,x\n1\n"
        report = profile_csv(text)
        self.assertEqual(
            [(i["line"], i["kind"], i["column"]) for i in report["issues"]],
            [
                (1, "duplicate_header", 1),
                (1, "high_null", 0),
                (1, "high_null", 1),
                (3, "ragged_row", None),
            ],
        )


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["issues"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["issues"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        text = "id,when,score\n1,2024-01-01,9.5\n2,,x\n3,2024-03-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(
            [c["name"] for c in json.loads(first)["columns"]], ["id", "when", "score"]
        )


if __name__ == "__main__":
    unittest.main()
