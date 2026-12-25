import json
import unittest

from repo_ready.csv_profiler_d25o4_027 import classify_value, profile_csv


def by_kind(report, kind):
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTest(unittest.TestCase):
    def test_kinds(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            ".5": "float",
            "1e3": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-5": "string",
            "nan": "string",
            "1e999": "string",
            "hello": "string",
        }
        for value, kind in cases.items():
            with self.subTest(value=value):
                self.assertEqual(classify_value(value), kind)


class ProfileCsvTest(unittest.TestCase):
    def test_infers_types_bounds_and_counts(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-03-01,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,true,2024-01-15,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["dialect"], {"delimiter": ",", "header_line": 1})
        self.assertEqual(report["anomalies"], [])
        columns = {column["name"]: column for column in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3, 4, 5])

        self.assertEqual(columns["id"]["type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (9.5, 10.0))
        self.assertEqual(columns["price"]["null_count"], 1)
        self.assertAlmostEqual(columns["price"]["null_rate"], 0.333333)
        self.assertEqual(columns["active"]["type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["name"]["type"], "string")
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("ann", "bob"))

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-02-29\n2024-13-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2023-12-31", "2024-03-01"))
        drift = by_kind(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 5)
        self.assertEqual(drift[0]["actual"], "string")

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,false\nlots,true\n4,7\n5.5,false\n"
        report = profile_csv(text)
        qty, flag = report["columns"]
        self.assertEqual(qty["type"], "float")
        self.assertEqual((qty["min"], qty["max"]), (1, 5.5))
        self.assertEqual(flag["type"], "bool")
        drift = [(d["line"], d["column"], d["expected"], d["actual"], d["value"]) for d in by_kind(report, "type_drift")]
        self.assertEqual(drift, [(4, 1, "float", "string", "lots"), (5, 2, "bool", "int", "7")])

    def test_string_column_accepts_any_value(self) -> None:
        report = profile_csv("code\nabc\nxyz\n12\n")
        self.assertEqual(report["columns"][0]["type"], "string")
        self.assertEqual(by_kind(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [(r["line"], r["expected"], r["actual"]) for r in by_kind(report, "ragged_row")]
        self.assertEqual(ragged, [(3, 3, 2), (5, 3, 4)])
        c_column = report["columns"][2]
        self.assertEqual(c_column["null_count"], 1)
        self.assertEqual((c_column["min"], c_column["max"]), (3, 8))

    def test_line_numbers_follow_multiline_records(self) -> None:
        report = profile_csv('id,note\n1,"a\nb"\n2,c\nzz,d\n3\n')
        self.assertEqual(report["row_count"], 4)
        self.assertEqual([d["line"] for d in by_kind(report, "type_drift")], [5])
        self.assertEqual([r["line"] for r in by_kind(report, "ragged_row")], [6])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name,id\n1,a,2,b,3\n")
        dupes = [(d["line"], d["column"], d["name"]) for d in by_kind(report, "duplicate_header")]
        self.assertEqual(dupes, [(1, 3, "id"), (1, 4, "name"), (1, 5, "id")])
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "id"])
        self.assertEqual([c["max"] for c in report["columns"]], [1, "a", 2, "b", 3])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,null\n4,x\n"
        report = profile_csv(text)
        high = by_kind(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["column"], high[0]["name"], high[0]["line"]), (2, "b", None))
        self.assertEqual(high[0]["null_rate"], 0.75)
        self.assertEqual(by_kind(profile_csv(text, null_threshold=0.8), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\r\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["row_count"], 0)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertIsNone(report["dialect"]["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            report["columns"][0],
            {"index": 1, "name": "a", "type": "string", "null_count": 0, "null_rate": 0.0,
             "distinct_count": 0, "min": None, "max": None},
        )
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_and_overrides_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])
        report = profile_csv("a;b\n1;2\n", delimiter=",")
        self.assertEqual([c["name"] for c in report["columns"]], ["a;b"])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2\n2024-01-01,b,c\n,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        kinds = [(a["kind"], a["line"]) for a in json.loads(first)["anomalies"]]
        self.assertEqual(kinds[0], ("duplicate_header", 1))
        self.assertEqual(kinds[1], ("ragged_row", 2))


if __name__ == "__main__":
    unittest.main()
