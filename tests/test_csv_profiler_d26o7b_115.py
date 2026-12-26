import json
import unittest

from repo_ready.csv_profiler_d26o7b_115 import profile_csv


def _kinds(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestTypeInference(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,score,active,label\n"
            "1,1.5,true,a\n"
            "2,2,FALSE,b\n"
            "3,-0.25,true,a\n"
        )
        columns = profile_csv(text)["columns"]
        self.assertEqual([c["name"] for c in columns], ["id", "score", "active", "label"])
        self.assertEqual([c["type"] for c in columns], ["int", "float", "bool", "string"])
        self.assertEqual((columns[0]["min"], columns[0]["max"]), (1, 3))
        self.assertEqual((columns[1]["min"], columns[1]["max"]), (-0.25, 2.0))
        self.assertEqual((columns[2]["min"], columns[2]["max"]), (False, True))
        self.assertEqual((columns[3]["min"], columns[3]["max"]), ("a", "b"))
        self.assertEqual(columns[3]["distinct_count"], 2)
        self.assertEqual(columns[1]["type_counts"], {"int": 1, "float": 2})

    def test_iso_dates(self) -> None:
        text = "when\n2024-03-01\n2023-12-31\n2024-02-30\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([(a["line"], a["column"]) for a in drift], [(4, 0)])

    def test_nulls_and_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n,n/a\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(b["distinct_count"], 1)
        high = _kinds(report, "high_null")
        self.assertEqual([(h["line"], h["column"]) for h in high], [(1, 1)])

    def test_all_null_column_is_string_without_bounds(self) -> None:
        column = profile_csv("a,b\n1,\n2,\n")["columns"][1]
        self.assertEqual(column["type"], "string")
        self.assertIsNone(column["min"])
        self.assertIsNone(column["max"])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows_report_physical_lines(self) -> None:
        text = 'a,b\n1,2\n\n3\n"multi\nline",4,5\n6,7\n'
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([r["line"] for r in ragged], [4, 5])
        self.assertIsNone(ragged[0]["column"])
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id ,name\n1,a,2,b\n")
        dup = _kinds(report, "duplicate_header")
        self.assertEqual([(d["line"], d["column"]) for d in dup], [(2, 2), (2, 3)])
        self.assertEqual(report["header_line"], 2)

    def test_type_drift_lines(self) -> None:
        text = "n\n1\n2\noops\n4\n"
        report = profile_csv(text)
        self.assertEqual(report["columns"][0]["type"], "int")
        self.assertEqual(report["columns"][0]["max"], 4)
        drift = _kinds(report, "type_drift")
        self.assertEqual([(d["line"], d["column"]) for d in drift], [(4, 0)])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "string"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,id,d\n1,x,2024-01-01\n2\nz,y,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [a["line"] for a in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
