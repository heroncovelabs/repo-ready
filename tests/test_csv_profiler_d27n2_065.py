import json
import unittest

from repo_ready.csv_profiler_d27n2_065 import classify_value, profile_csv


def anomalies_of(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTestCase(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "": None,
            " NULL ": None,
            "n/a": None,
            "True": "bool",
            "no": "bool",
            "-42": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "inf": "string",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "20240101": "int",
            "hello": "string",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), expected)


class ProfileCsvTestCase(unittest.TestCase):
    def test_types_bounds_and_nulls(self) -> None:
        text = (
            "id,price,active,joined,city\n"
            "1,9.5,true,2024-01-05,Oslo\n"
            "2,10,false,2023-12-31,Bergen\n"
            "3,,yes,2024-03-01,Oslo\n"
        )
        report = profile_csv(text)
        columns = {column["name"]: column for column in report["columns"]}
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["header_line"], 1)
        self.assertEqual([column["index"] for column in report["columns"]], [1, 2, 3, 4, 5])

        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (9.5, 10.0))
        self.assertEqual(columns["price"]["null_count"], 1)
        self.assertEqual(columns["price"]["null_rate"], 0.333333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual(columns["city"]["type"], "string")
        self.assertEqual(columns["city"]["distinct_count"], 2)
        self.assertEqual((columns["city"]["min"], columns["city"]["max"]), ("Bergen", "Oslo"))
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        report = profile_csv("day\n2024-02-29\n2023-01-01\n2024-12-31\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-01-01", "2024-12-31"))

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "n\n1\n2\nabc\n3\n2024-01-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "string")
        self.assertEqual(column["dominant_type"], "int")
        self.assertEqual(column["type_counts"], {"int": 3, "iso_date": 1, "string": 1})
        self.assertEqual((column["min"], column["max"]), (1, 3))
        drift = anomalies_of(report, "type_drift")
        self.assertEqual([(item["line"], item["found"]) for item in drift], [(4, "string"), (6, "iso_date")])

    def test_ragged_rows_with_blank_and_multiline_records(self) -> None:
        text = 'a,b\n1,2\n\n3\n"x\ny",5,6\n7,8\n'
        report = profile_csv(text)
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual([(item["line"], item["found"]) for item in ragged], [(4, 1), (5, 3)])
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["columns"][1]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id, name ,id,name\n1,a,2,b\n")
        duplicates = anomalies_of(report, "duplicate_header")
        self.assertEqual(
            [(item["name"], item["line"], item["columns"]) for item in duplicates],
            [("id", 1, [1, 3]), ("name", 1, [2, 4])],
        )
        self.assertEqual([column["name"] for column in report["columns"]], ["id", "name", "id", "name"])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text, high_null_threshold=0.5)
        high_null = anomalies_of(report, "high_null")
        self.assertEqual(len(high_null), 1)
        self.assertEqual(high_null[0]["name"], "b")
        self.assertEqual(high_null[0]["lines"], [2, 3])
        self.assertEqual(high_null[0]["null_rate"], 0.666667)
        self.assertIs(report["anomalies"][-1], high_null[0])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\N{BYTE ORDER MARK}"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertIsNone(report["header_line"])

    def test_header_only_and_all_null_column(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(report["columns"][0]["type"], None)
        self.assertEqual(report["columns"][0]["null_rate"], 0.0)
        self.assertEqual(report["anomalies"], [])

        report = profile_csv("a\n\nnull\n")
        self.assertIsNone(report["columns"][0]["type"])
        self.assertEqual(anomalies_of(report, "high_null")[0]["lines"], [3])

    def test_delimiter_sniffing(self) -> None:
        self.assertEqual(profile_csv("a;b;c\n1;2;3\n")["dialect"], {"delimiter": ";"})
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"], {"delimiter": "\t"})
        self.assertEqual(profile_csv("single\n1\n")["dialect"], {"delimiter": ","})
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["column_count"], 1)

    def test_deterministic_json_serializable(self) -> None:
        text = "id,id,v\n1,2,3\n4,x\n5,6,2024-01-01\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        lines = [item["line"] for item in profile_csv(text)["anomalies"] if item["line"] is not None]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
