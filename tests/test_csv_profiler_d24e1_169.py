import json
import unittest

from repo_ready.csv_profiler_d24e1_169 import profile_csv


def _column(report: dict, name: str) -> dict:
    return next(c for c in report["columns"] if c["name"] == name)


def _kinds(report: dict, kind: str) -> list[dict]:
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-01-31,bob\n"
            "1,2,False,2023-12-01,alice\n"
            "2,-0.25,true,2024-02-29,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(
            [(c["name"], c["type"]) for c in report["columns"]],
            [("id", "int"), ("score", "float"), ("active", "bool"),
             ("joined", "iso_date"), ("name", "string")],
        )
        self.assertEqual((_column(report, "id")["min"], _column(report, "id")["max"]), (1, 3))
        self.assertEqual(_column(report, "score")["min"], -0.25)
        self.assertEqual(_column(report, "score")["max"], 2.0)
        self.assertEqual(_column(report, "active")["distinct_count"], 2)
        self.assertEqual(_column(report, "name")["min"], "alice")
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "d\n2024-03-01\n2023-02-28\n2023-02-30\n"
        report = profile_csv(text)
        column = _column(report, "d")
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-02-28", "2024-03-01"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, 1)])
        self.assertIn("string", drift[0]["message"])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "a,b\n1,x\n2,y\noops,z\n4,5\n"
        report = profile_csv(text)
        self.assertEqual(_column(report, "a")["type"], "int")
        self.assertEqual(_column(report, "b")["type"], "string")
        self.assertEqual(
            [(a["line"], a["column"]) for a in _kinds(report, "type_drift")],
            [(4, 1), (5, 2)],
        )
        self.assertEqual(_column(report, "a")["max"], 4)

    def test_nulls_and_high_null(self) -> None:
        text = "a,b\n1,\n,NULL\n3,n/a\n,x\n"
        report = profile_csv(text, null_threshold=0.5)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (2, 0.5))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["distinct_count"], 1)
        high = _kinds(report, "high_null")
        self.assertEqual([(h["line"], h["column"]) for h in high], [(1, 2)])

    def test_all_null_column(self) -> None:
        report = profile_csv("a\nNULL\nnone\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "string")
        self.assertEqual((column["min"], column["max"]), (None, None))
        self.assertEqual(column["null_rate"], 1.0)


class TestStructure(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([(r["line"], r["column"]) for r in ragged], [(3, None), (4, None)])
        self.assertIn("found 2", ragged[0]["message"])
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_line_numbers_with_blank_lines_and_multiline_fields(self) -> None:
        text = '\na,b\n1,"multi\nline"\n\n2,x,extra\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([r["line"] for r in _kinds(report, "ragged_row")], [6])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        dupes = _kinds(report, "duplicate_header")
        self.assertEqual([(d["line"], d["column"]) for d in dupes], [(1, 3), (1, 4), (1, 5)])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a\n1\n")["dialect"]["delimiter"], ",")
        report = profile_csv("a|b\n1|2\n", delimiter=",")
        self.assertEqual([c["name"] for c in report["columns"]], ["a|b"])


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "b,a,b\n1,x\n2.5,2024-01-01,y\n,,\ntrue,z,1\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([c["name"] for c in report["columns"]], ["b", "a", "b"])
        keys = [(a["line"], a["column"] or 0, a["kind"]) for a in report["anomalies"]]
        self.assertEqual(keys, sorted(keys))


if __name__ == "__main__":
    unittest.main()
