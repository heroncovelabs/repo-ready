import json
import unittest

from repo_ready.csv_profiler_d26o8a_003 import classify_value, profile_csv


def by_kind(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value(" 42 "), "int")
        self.assertEqual(classify_value("-7"), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("inf"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_nulls(self) -> None:
        for value in ("", "  ", "NA", "n/a", "null", "None"):
            self.assertIsNone(classify_value(value), value)


class ProfileCsvTestCase(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(report["anomalies"], [])

    def test_column_profiles(self) -> None:
        text = "id,score,active,joined,name\n1,2.5,true,2024-01-31,ann\n2,3,false,2023-12-01,bob\n3,,TRUE,2024-06-15,ann\n"
        report = profile_csv(text)
        cols = {col["name"]: col for col in report["columns"]}
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3, 4])
        self.assertEqual(cols["id"]["type"], "int")
        self.assertEqual((cols["id"]["min"], cols["id"]["max"]), (1, 3))
        self.assertEqual(cols["score"]["type"], "float")
        self.assertEqual((cols["score"]["min"], cols["score"]["max"]), (2.5, 3.0))
        self.assertEqual(cols["score"]["null_count"], 1)
        self.assertEqual(cols["score"]["null_rate"], 0.333333)
        self.assertEqual(cols["active"]["type"], "bool")
        self.assertEqual((cols["active"]["min"], cols["active"]["max"]), (False, True))
        self.assertEqual(cols["name"]["distinct_count"], 2)
        self.assertEqual((cols["name"]["min"], cols["name"]["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("d\n2024-03-01\n2023-11-30\n2024-02-29\n2024-13-01\n")
        col = report["columns"][0]
        self.assertEqual(col["type"], "iso_date")
        self.assertEqual((col["min"], col["max"]), ("2023-11-30", "2024-03-01"))
        self.assertEqual(col["type_counts"], {"iso_date": 3, "string": 1})
        drift = by_kind(report, "type_drift")
        self.assertEqual([(item["line"], item["value"]) for item in drift], [(5, "2024-13-01")])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,false\nabc,yes\n4.5,true\n\n6,false\n"
        report = profile_csv(text)
        qty = report["columns"][0]
        self.assertEqual(qty["type"], "float")
        self.assertEqual(qty["type_counts"], {"int": 3, "float": 1, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1.0, 6.0))
        drift = by_kind(report, "type_drift")
        self.assertEqual(
            [(item["line"], item["column"], item["expected"], item["actual"]) for item in drift],
            [(4, 0, "float", "string"), (4, 1, "bool", "string")],
        )

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = by_kind(report, "ragged_row")
        self.assertEqual(
            [(item["line"], item["expected_fields"], item["actual_fields"]) for item in ragged],
            [(3, 3, 2), (4, 3, 4)],
        )
        self.assertEqual(report["columns"][2]["null_count"], 1)
        self.assertEqual(report["columns"][2]["max"], 8)

    def test_multiline_field_keeps_physical_line_numbers(self) -> None:
        text = 'note,n\n"first\nsecond",1\nok,2,extra\n'
        report = profile_csv(text)
        self.assertEqual([item["line"] for item in by_kind(report, "ragged_row")], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,id\n1,a,2,b,3\n")
        self.assertEqual(report["header_line"], 2)
        dupes = by_kind(report, "duplicate_header")
        self.assertEqual(
            [(item["line"], item["column"], item["name"], item["first_column"]) for item in dupes],
            [(2, 2, "id", 0), (2, 3, "name", 1), (2, 4, "id", 0)],
        )
        self.assertEqual(len(report["columns"]), 5)

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text)
        high = by_kind(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], 1)
        self.assertEqual(high[0]["null_rate"], 0.75)
        self.assertEqual(high[0]["null_lines"], [2, 3, 5])
        self.assertEqual(by_kind(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_delimiter_sniffing(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([col["name"] for col in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a|b\n1|2\n", delimiter="|")["columns"][1]["max"], 2)

    def test_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2\n2024-01-01,,z\n,3,q,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        kinds = [item["kind"] for item in profile_csv(text)["anomalies"]]
        order = ["duplicate_header", "ragged_row", "high_null", "type_drift"]
        self.assertEqual(kinds, sorted(kinds, key=order.index))


if __name__ == "__main__":
    unittest.main()
