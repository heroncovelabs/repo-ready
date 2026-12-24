import json
import unittest

from repo_ready.csv_profiler_d24a6_157 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_types(self) -> None:
        self.assertEqual(classify_value("-42"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("2e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertEqual(classify_value("hello"), "string")


class ProfileCsvTestCase(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(column(report, "a")["null_rate"], 0.0)
        self.assertEqual(column(report, "a")["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_column_stats(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,bob\n"
            "2,10,false,2023-12-31,alice\n"
            "3,,TRUE,2024-03-01,bob\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(
            [(col["name"], col["type"]) for col in report["columns"]],
            [
                ("id", "int"),
                ("price", "float"),
                ("active", "bool"),
                ("joined", "iso_date"),
                ("name", "string"),
            ],
        )
        ids = column(report, "id")
        self.assertEqual((ids["min"], ids["max"], ids["distinct_count"]), (1, 3, 3))
        price = column(report, "price")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertEqual(price["null_rate"], 0.333333)
        active = column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))
        name = column(report, "name")
        self.assertEqual((name["min"], name["max"], name["distinct_count"]), ("alice", "bob", 2))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-01-01\n2024-13-01\n")
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-01-01", "2024-02-29"))
        drift = kinds(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["actual"], "string")
        self.assertEqual(drift[0]["value"], "2024-13-01")

    def test_mixed_types_drift(self) -> None:
        text = "n,v\n1,a\n2,b\nthree,c\n4.5,d\n"
        report = profile_csv(text)
        n = column(report, "n")
        self.assertEqual(n["type"], "float")
        self.assertEqual((n["min"], n["max"]), (1.0, 4.5))
        drift = kinds(report, "type_drift")
        self.assertEqual(
            [(a["line"], a["column"], a["expected"], a["actual"], a["value"]) for a in drift],
            [(4, 0, "float", "string", "three")],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = kinds(report, "ragged_row")
        self.assertEqual(
            [(a["line"], a["expected"], a["actual"]) for a in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(column(report, "c")["null_count"], 1)
        self.assertEqual(column(report, "c")["max"], 8)

    def test_line_numbers_skip_blank_and_multiline_records(self) -> None:
        text = 'a,b\n\n1,"x\ny"\n2\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 2)
        ragged = kinds(report, "ragged_row")
        self.assertEqual([a["line"] for a in ragged], [5])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,x\n1,a,2,b,c\n")
        dups = kinds(report, "duplicate_header")
        self.assertEqual(
            [(a["line"], a["name"], a["indices"]) for a in dups],
            [(1, "id", [0, 2]), (1, "name", [1, 3])],
        )
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n3,x\n"
        report = profile_csv(text)
        high = kinds(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["name"], "b")
        self.assertEqual(high[0]["null_rate"], 0.666667)
        self.assertEqual(high[0]["lines"], [2, 3])
        self.assertEqual(kinds(profile_csv(text, null_threshold=0.9), "high_null"), [])

    def test_dialect_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["column_count"], 2)

    def test_deterministic_and_json_serializable(self) -> None:
        text = "b,a,b\n1,x,2024-01-01\n,y\nz,,3\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual([col["name"] for col in report["columns"]], ["b", "a", "b"])
        lines = [a["line"] for a in report["anomalies"] if a["line"] is not None]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
