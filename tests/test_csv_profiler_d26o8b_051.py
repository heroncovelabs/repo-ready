import json
import unittest

from repo_ready.csv_profiler_d26o8b_051 import (
    DUPLICATE_HEADER,
    HIGH_NULL,
    RAGGED_ROW,
    TYPE_DRIFT,
    infer_value_type,
    profile_csv,
)


def _anomalies(report, kind):
    return [a for a in report["anomalies"] if a["kind"] == kind]


class TestInferValueType(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-3.5e2"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("2023-02-29"), "string")
        self.assertEqual(infer_value_type("nan"), "string")
        self.assertEqual(infer_value_type("hello"), "string")


class TestProfileCsv(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,score,active,name\n"
            "1,1.5,true,ann\n"
            "2,3,false,bob\n"
            "3,x,true,\n"
            "4,-2.25,maybe,dee\n"
        )
        report = profile_csv(text)
        id_col, score, active, name = report["columns"]
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            id_col,
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 4,
                "min": 1,
                "max": 4,
            },
        )
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (-2.25, 3.0))
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["null_count"], 1)
        self.assertEqual(name["null_rate"], 0.25)
        self.assertEqual((name["min"], name["max"]), ("ann", "dee"))
        drift = _anomalies(report, TYPE_DRIFT)
        self.assertEqual(
            [(a["line"], a["column"]) for a in drift],
            [(4, "score"), (5, "active")],
        )
        self.assertEqual(drift[0]["detail"], "expected float, found string")

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\nsoon\n"
        report = profile_csv(text)
        (day,) = report["columns"]
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(day["distinct_count"], 4)
        self.assertEqual(
            [a["line"] for a in _anomalies(report, TYPE_DRIFT)], [5]
        )

    def test_ragged_rows_report_start_line(self) -> None:
        text = 'a,b\n1,2\n3\n"multi\nline",5,6\n7,8\n'
        report = profile_csv(text)
        ragged = _anomalies(report, RAGGED_ROW)
        self.assertEqual([a["line"] for a in ragged], [3, 4])
        self.assertEqual(ragged[0]["detail"], "expected 2 fields, found 1")
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("x,y,x,x\n1,2,3,4\n")
        dupes = _anomalies(report, DUPLICATE_HEADER)
        self.assertEqual([a["column_index"] for a in dupes], [2, 3])
        self.assertTrue(all(a["line"] == 1 for a in dupes))
        self.assertEqual(dupes[0]["detail"], "duplicates column 0")
        self.assertEqual([c["max"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_column(self) -> None:
        text = "\n\nk,v\n1,\n2,NULL\n3,n/a\n4,9\n"
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 3)
        (high,) = _anomalies(report, HIGH_NULL)
        self.assertEqual((high["line"], high["column"]), (3, "v"))
        self.assertEqual(report["columns"][1]["null_rate"], 0.75)
        self.assertEqual(report["columns"][1]["type"], "int")

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string"] * 2)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x,\n2\n3,4,5,6\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        report = json.loads(first)
        self.assertEqual([c["index"] for c in report["columns"]], [0, 1, 2])
        keys = [(a["line"], a["kind"]) for a in report["anomalies"]]
        self.assertEqual(keys, sorted(keys, key=lambda k: k[0]))


if __name__ == "__main__":
    unittest.main()
