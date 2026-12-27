import json
import unittest

from repo_ready.csv_profiler_d27o9a_163 import (
    BYTE_ORDER_MARK,
    detect_delimiter,
    infer_value_type,
    profile_csv,
)


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def anomalies_of(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class TestValueTypes(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(infer_value_type("42"), "int")
        self.assertEqual(infer_value_type("-7"), "int")
        self.assertEqual(infer_value_type("3.5"), "float")
        self.assertEqual(infer_value_type("1e3"), "float")
        self.assertEqual(infer_value_type("TRUE"), "bool")
        self.assertEqual(infer_value_type("no"), "bool")
        self.assertEqual(infer_value_type("2024-02-29"), "iso_date")
        self.assertEqual(infer_value_type("hello"), "string")

    def test_invalid_dates_and_non_finite_floats_are_strings(self) -> None:
        self.assertEqual(infer_value_type("2023-02-29"), "string")
        self.assertEqual(infer_value_type("2024-13-01"), "string")
        self.assertEqual(infer_value_type("nan"), "string")
        self.assertEqual(infer_value_type("inf"), "string")


class TestColumnProfiles(unittest.TestCase):
    def test_types_bounds_nulls_and_distinct_counts(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,alice\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,yes,2024-03-01,alice\n"
            "3,1.25,NA,,carol\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual(
            [col["name"] for col in report["columns"]],
            ["id", "price", "active", "joined", "name"],
        )

        ids = column(report, "id")
        self.assertEqual((ids["type"], ids["min"], ids["max"]), ("int", 1, 3))
        self.assertEqual(ids["distinct_count"], 3)
        self.assertEqual(ids["null_rate"], 0.0)

        price = column(report, "price")
        self.assertEqual((price["type"], price["min"], price["max"]), ("float", 1.25, 10.0))
        self.assertEqual((price["null_count"], price["null_rate"]), (1, 0.25))

        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))

        joined = column(report, "joined")
        self.assertEqual(joined["type"], "iso_date")
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-31", "2024-03-01"))

        name = column(report, "name")
        self.assertEqual((name["type"], name["min"], name["max"]), ("string", "alice", "carol"))
        self.assertEqual(name["distinct_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection_and_bom(self) -> None:
        self.assertEqual(detect_delimiter("a;b;c"), ";")
        self.assertEqual(detect_delimiter("a\tb"), "\t")
        self.assertEqual(detect_delimiter("single"), ",")
        report = profile_csv(BYTE_ORDER_MARK + "a;b\n1;2\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])

    def test_quoted_multiline_field_keeps_start_line(self) -> None:
        text = 'id,note\n1,"line one\nline two"\nx,plain\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(4, "x")])


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,code\n1,a\n2,b\noops,c\n4.5,d\n\n7,8\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "float")
        self.assertEqual(column(report, "qty")["max"], 7.0)
        drift = anomalies_of(report, "type_drift")
        self.assertEqual(
            [(d["line"], d["column"], d["expected"], d["found"]) for d in drift],
            [(4, "qty", "float", "string"), (7, "code", "string", "int")],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual(
            ragged,
            [
                {"kind": "ragged_row", "line": 3, "expected": 3, "found": 2},
                {"kind": "ragged_row", "line": 4, "expected": 3, "found": 4},
            ],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,x,2\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(
            anomalies_of(report, "duplicate_header"),
            [{"kind": "duplicate_header", "line": 2, "column": "id", "indices": [0, 2]}],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,null\n3,4\n"
        report = profile_csv(text)
        high = anomalies_of(report, "high_null")
        self.assertEqual(
            high,
            [
                {
                    "kind": "high_null",
                    "column": "b",
                    "index": 1,
                    "null_rate": 0.6667,
                    "lines": [2, 3],
                }
            ],
        )
        self.assertEqual(anomalies_of(profile_csv(text, null_threshold=0.9), "high_null"), [])

    def test_anomalies_are_ordered_by_kind_then_line(self) -> None:
        text = "a,a\nx,1\n,2,3\n,y\n"
        kinds = [item["kind"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(kinds, ["duplicate_header", "ragged_row", "type_drift", "high_null"])


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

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

    def test_crlf_line_endings(self) -> None:
        report = profile_csv("d\r\n2024-01-01\r\nbad\r\n")
        self.assertEqual(column(report, "d")["type"], "iso_date")
        self.assertEqual(anomalies_of(report, "type_drift")[0]["line"], 3)


class TestDeterminism(unittest.TestCase):
    def test_report_is_json_serializable_and_stable(self) -> None:
        text = "a,a,b\n1,2\nx,2024-01-01,true,9\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
