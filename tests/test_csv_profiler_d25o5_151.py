import json
import unittest

from repo_ready.csv_profiler_d25o5_151 import (
    DUPLICATE_HEADER,
    HIGH_NULL,
    RAGGED_ROW,
    TYPE_DRIFT,
    infer_value_type,
    profile_csv,
)


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestValueTypes(unittest.TestCase):
    def test_scalar_inference(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-3.5e2"), "float")
        self.assertEqual(infer_value_type("Yes"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("2023-02-29"), "string")
        self.assertEqual(infer_value_type("nan"), "string")
        self.assertEqual(infer_value_type("hello"), "string")


class TestColumnProfiles(unittest.TestCase):
    def test_mixed_types(self) -> None:
        report = profile_csv(
            "id,score,active,name\n"
            "1,2.5,true,ann\n"
            "2,3,false,bob\n"
            "3,,yes,ann\n"
            "4,1.25,no,\n"
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(
            column(report, "id"),
            {
                "index": 1,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 4,
                "min": 1,
                "max": 4,
            },
        )
        score = column(report, "score")
        self.assertEqual(score["type"], "float")
        self.assertEqual((score["min"], score["max"]), (1.25, 3.0))
        self.assertEqual(score["null_rate"], 0.25)
        active = column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-03-01\n2023-12-31\n2024-01-15\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))

    def test_type_drift_line_numbers(self) -> None:
        report = profile_csv("qty,when\n1,2024-01-01\n2,2024-01-02\noops,2024-13-40\n4,2024-01-04\n")
        drift = kinds(report, TYPE_DRIFT)
        self.assertEqual([(d["lines"], d["name"]) for d in drift], [([4], "qty"), ([4], "when")])
        self.assertEqual(column(report, "qty")["max"], 4)

    def test_multiline_field_keeps_physical_line_numbers(self) -> None:
        report = profile_csv('n,note\n1,"two\nlines"\nx,ok\n')
        drift = kinds(report, TYPE_DRIFT)
        self.assertEqual(drift[0]["lines"], [4])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        report = profile_csv("a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n")
        ragged = kinds(report, RAGGED_ROW)
        self.assertEqual([r["lines"] for r in ragged], [[3], [5]])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name\n1,a,2,b\n")
        dupes = kinds(report, DUPLICATE_HEADER)
        self.assertEqual([(d["column"], d["name"], d["lines"]) for d in dupes], [(3, "id", [1]), (4, "name", [1])])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n", null_threshold=0.5)
        high = kinds(report, HIGH_NULL)
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["name"], high[0]["lines"]), ("b", [2, 3]))


class TestReportShape(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

    def test_sniffed_delimiter(self) -> None:
        report = profile_csv("x;y\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["name"] for c in report["columns"]], ["x", "y"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,a\n3\n,4,5\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
