import json
import unittest

from repo_ready.csv_profiler_d24a6_133 import profile_csv


def kinds(report: dict) -> list[tuple[str, int]]:
    return [(item["kind"], item["line"]) for item in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,score,active,joined,name\n"
            "3,1.5,true,2024-03-01,bob\n"
            "1,2,false,2023-12-31,alice\n"
            "2,-0.5,yes,2024-01-15,carol\n"
        )
        columns = {col["name"]: col for col in profile_csv(text)["columns"]}

        self.assertEqual(
            [(name, col["type"]) for name, col in columns.items()],
            [
                ("id", "int"),
                ("score", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["score"]["min"], columns["score"]["max"]), (-0.5, 2.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(
            (columns["joined"]["min"], columns["joined"]["max"]), ("2023-12-31", "2024-03-01")
        )
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "carol"))
        self.assertEqual(columns["active"]["distinct_count"], 3)

    def test_invalid_iso_date_is_string(self) -> None:
        report = profile_csv("d\n2024-02-30\n2024-02-29\n2024-02-29\n")
        column = report["columns"][0]

        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["distinct_count"], 2)
        self.assertEqual(column["max"], "2024-02-29")
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "type_drift",
                    "line": 2,
                    "index": 0,
                    "column": "d",
                    "expected": "iso_date",
                    "actual": "string",
                    "value": "2024-02-30",
                }
            ],
        )

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,5\n"
        report = profile_csv(text)

        self.assertEqual([col["type"] for col in report["columns"]], ["int", "string"])
        self.assertEqual(report["columns"][0]["max"], 4)
        drift = [(a["line"], a["column"], a["actual"]) for a in report["anomalies"]]
        self.assertEqual(drift, [(4, "qty", "string"), (5, "label", "int")])

    def test_ints_widen_to_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")

        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["columns"][0]["max"], 3.0)
        self.assertEqual(report["anomalies"], [])

    def test_null_rates(self) -> None:
        report = profile_csv("a,b\n1,\n,NULL\n3,n/a\n4,x\n")
        a, b = report["columns"]

        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(
            report["anomalies"],
            [
                {
                    "kind": "high_null",
                    "line": 1,
                    "index": 1,
                    "column": "b",
                    "null_rate": 0.75,
                    "null_lines": [2, 3, 4],
                }
            ],
        )


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text, null_threshold=1.0)

        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(
            [(a["line"], a["expected_fields"], a["actual_fields"]) for a in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name\n1,a,2,b\n")

        self.assertEqual(report["header"], ["id", "name", "id", "name"])
        self.assertEqual(
            [(a["kind"], a["line"], a["index"]) for a in report["anomalies"]],
            [("duplicate_header", 2, 2), ("duplicate_header", 2, 3)],
        )

    def test_line_numbers_follow_multiline_and_blank_records(self) -> None:
        text = 'n,note\n1,"two\nlines"\n\nx,ok\n'
        report = profile_csv(text)

        self.assertEqual(report["row_count"], 2)
        self.assertEqual(kinds(report), [("type_drift", 5)])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")

        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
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
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n")["dialect"]["delimiter"], ";")
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a;b\n1;2\n", delimiter=",")["header"], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,m\n1,2024-01-01,x\n,oops,y\n3,2024-01-02\n"
        first = profile_csv(text)

        self.assertEqual([col["name"] for col in first["columns"]], ["z", "a", "m"])
        self.assertEqual(json.dumps(first), json.dumps(profile_csv(text)))
        self.assertEqual(json.loads(json.dumps(first)), first)
        lines = [a["line"] for a in first["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
