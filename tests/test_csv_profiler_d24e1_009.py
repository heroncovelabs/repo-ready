import json
import unittest

from repo_ready.csv_profiler_d24e1_009 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(classify_value("42"), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("hello"), "string")


class ProfileCsvTestCase(unittest.TestCase):
    def test_infers_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,true,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"])

        self.assertEqual((column(report, "id")["min"], column(report, "id")["max"]), (1, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        self.assertEqual((column(report, "active")["min"], column(report, "active")["max"]), (False, True))
        self.assertEqual(column(report, "name")["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2021-07-04\n2022-13-01\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2021-07-04", "2024-02-29"))
        drift = kinds(report, "type_drift")
        self.assertEqual([(d["line"], d["detail"]["actual"]) for d in drift], [(4, "string")])

    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,false\nabc,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "qty")["type"], "int")
        self.assertEqual(column(report, "qty")["max"], 4)
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(d["line"], d["column"], d["detail"]["expected"], d["detail"]["actual"]) for d in drift],
            [(4, "qty", "int", "string"), (5, "flag", "bool", "int")],
        )

    def test_int_and_float_widen_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(column(report, "x")["type"], "float")
        self.assertEqual(kinds(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(r["line"], r["detail"]["actual_fields"]) for r in ragged],
            [(3, 2), (5, 4)],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_line_numbers_follow_multiline_quoted_fields(self) -> None:
        text = 'a,b\n"multi\nline",1\nx\n'
        report = profile_csv(text)
        self.assertEqual([r["line"] for r in kinds(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id\n1,a,2\n")
        dupes = kinds(report, "duplicate_header")
        self.assertEqual(len(dupes), 1)
        self.assertEqual(dupes[0]["line"], 2)
        self.assertEqual(dupes[0]["column"], "id")
        self.assertEqual(dupes[0]["detail"]["positions"], [1, 3])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NULL\n3,x\n", high_null_threshold=0.6)
        high = kinds(report, "high_null")
        self.assertEqual([(h["column"], h["detail"]["null_rate"]) for h in high], [("b", 0.666667)])
        self.assertIsNone(high[0]["line"])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            column(report, "a"),
            {"name": "a", "position": 1, "type": "string", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 0, "min": None, "max": None},
        )
        self.assertEqual(report["anomalies"], [])

    def test_detects_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,b\n1,x,\n2,y\n3,z,,9\nq,w,e\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [item["line"] for item in profile_csv(text)["anomalies"]]
        self.assertEqual(lines, sorted(lines, key=lambda n: (n is None, n or 0)))


if __name__ == "__main__":
    unittest.main()
