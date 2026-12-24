import json
import unittest

from repo_ready.csv_profiler_d24a6_221 import profile_csv


def column(report, name):
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report, kind):
    return [issue for issue in report["issues"] if issue["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,-2,FALSE,2023-12-31,alice\n"
            "2,10.25,true,2024-01-15,carol\n"
        )
        report = profile_csv(text)
        types = [(col["name"], col["type"]) for col in report["columns"]]
        self.assertEqual(
            types,
            [("id", "int"), ("score", "float"), ("active", "bool"), ("joined", "iso_date"), ("name", "string")],
        )
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        self.assertEqual((column(report, "score")["min"], column(report, "score")["max"]), (-2.0, 10.25))
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(
            (column(report, "joined")["min"], column(report, "joined")["max"]), ("2023-12-31", "2024-03-01")
        )
        self.assertEqual((column(report, "name")["min"], column(report, "name")["max"]), ("alice", "carol"))
        self.assertEqual(column(report, "active")["distinct_count"], 2)
        self.assertEqual(report["issues"], [])

    def test_null_rate_and_distinct_count(self) -> None:
        report = profile_csv("a,b\n1,x\n,x\nNA,y\n1,null\n")
        a = column(report, "a")
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (2, 0.5, 1))
        b = column(report, "b")
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (1, 0.25, 2))

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-13-01\n")
        self.assertEqual(column(report, "d")["type"], "string")

    def test_iso_dates_with_drift(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-02-29\nsoon\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(column(report, "d")["max"], "2024-02-29")
        drift = kinds(report, "type_drift")
        self.assertEqual([(i["line"], i["found"], i["value"]) for i in drift], [(4, "string", "soon")])


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,false\nabc,true\n4.5,7\n5,true\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "float")
        self.assertEqual((column(report, "qty")["min"], column(report, "qty")["max"]), (1.0, 5.0))
        drift = [(i["line"], i["column"], i["expected"], i["found"]) for i in kinds(report, "type_drift")]
        self.assertEqual(drift, [(4, "qty", "float", "string"), (5, "flag", "bool", "int")])

    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        ragged = [(i["line"], i["expected"], i["found"]) for i in kinds(report, "ragged_row")]
        self.assertEqual(ragged, [(3, 3, 2), (4, 3, 4)])
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_account_for_blank_and_multiline_records(self) -> None:
        text = '\nname,n\n"multi\nline",1\n\nx\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["row_count"], 2)
        self.assertEqual([i["line"] for i in kinds(report, "ragged_row")], [6])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,3\n")
        dupes = [(i["line"], i["column"], i["positions"]) for i in kinds(report, "duplicate_header")]
        self.assertEqual(dupes, [(1, "id", [1, 3]), (1, "name", [2, 4])])
        self.assertEqual([col["position"] for col in report["columns"]], [1, 2, 3, 4, 5])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n3,x\n", null_threshold=0.6)
        high = kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["column"], high[0]["line"], high[0]["null_lines"]), ("b", 1, [2, 3]))
        self.assertEqual(high[0]["null_rate"], 0.666667)

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)


class TestEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["issues"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual([col["type"] for col in report["columns"]], ["string", "string"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertIsNone(column(report, "a")["min"])
        self.assertEqual(report["issues"], [])

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b;c\n1;2;3\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b", "c"])
        self.assertEqual(profile_csv("a|b\n", delimiter=",")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "b,a,a\n1,x\n2,y,z,w\n,3.5,2024-01-01\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([col["name"] for col in report["columns"]], ["b", "a", "a"])
        keys = [(i["line"], i.get("position", 0)) for i in report["issues"]]
        self.assertEqual(keys, sorted(keys))


if __name__ == "__main__":
    unittest.main()
