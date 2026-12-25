import json
import unittest

from repo_ready.csv_profiler_d24e1_396 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def anomalies_of(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_classifies_each_type(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("True"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")


class ProfileCsvTestCase(unittest.TestCase):
    def test_mixed_types_inferred_per_column(self) -> None:
        text = (
            "id,price,active,name\n"
            "1,9.5,true,apple\n"
            "2,10,false,banana\n"
            "3,,yes,cherry\n"
        )
        report = profile_csv(text)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "name"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4])
        self.assertEqual(report["row_count"], 3)

        self.assertEqual(column(report, "id")["type"], "int")
        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))

        price = column(report, "price")
        self.assertEqual(price["type"], "float")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        self.assertEqual(price["distinct_count"], 2)

        active = column(report, "active")
        self.assertEqual(active["type"], "bool")
        self.assertEqual((active["min"], active["max"]), (False, True))

        name = column(report, "name")
        self.assertEqual(name["type"], "string")
        self.assertEqual((name["min"], name["max"]), ("apple", "cherry"))
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_reports_line_numbers(self) -> None:
        text = "id,qty\n1,5\n2,oops\n3,7\nx,8\n"
        report = profile_csv(text)
        drift = anomalies_of(report, "type_drift")
        self.assertEqual(
            [(d["line"], d["column"], d["expected"], d["actual"], d["value"]) for d in drift],
            [(3, "qty", "int", "string", "oops"), (5, "id", "int", "string", "x")],
        )
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual((column(report, "qty")["min"], column(report, "qty")["max"]), (5, 8))

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",7,8,9\n10,11,12\n'
        report = profile_csv(text)
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual(
            [(r["line"], r["expected"], r["actual"]) for r in ragged],
            [(4, 3, 2), (5, 3, 4)],
        )
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id\n1,a,2\n")
        duplicates = anomalies_of(report, "duplicate_header")
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0]["line"], 1)
        self.assertEqual(duplicates[0]["column"], "id")
        self.assertEqual(duplicates[0]["positions"], [1, 3])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])
        self.assertEqual([c["max"] for c in report["columns"]], [1, "a", 2])

    def test_high_null_column_lists_null_lines(self) -> None:
        text = "id,note\n1,\n2,NULL\n3,ok\n4,n/a\n"
        report = profile_csv(text)
        high_null = anomalies_of(report, "high_null")
        self.assertEqual(len(high_null), 1)
        self.assertEqual(high_null[0]["column"], "note")
        self.assertEqual(high_null[0]["null_rate"], 0.75)
        self.assertEqual(high_null[0]["lines"], [2, 3, 5])
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"], [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", chr(0xFEFF)):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["anomalies"], [])

    def test_header_only_input(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {
                "position": 1,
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

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\n2024-13-01\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([(d["line"], d["value"]) for d in drift], [(5, "2024-13-01")])

    def test_dialect_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["header"], ["a", "b"])
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("a;b\n1;2\n", delimiter=",")["header"], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,,2024-01-01\n2\nz,,2024-02-02\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        anomalies = [(item["kind"], item["line"]) for item in json.loads(first)["anomalies"]]
        self.assertEqual(
            anomalies,
            [
                ("duplicate_header", 1),
                ("ragged_row", 3),
                ("type_drift", 4),
                ("high_null", None),
            ],
        )


if __name__ == "__main__":
    unittest.main()
