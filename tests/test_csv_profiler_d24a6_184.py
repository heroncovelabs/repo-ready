import json
import unittest

from repo_ready.csv_profiler_d24a6_184 import profile_csv


def kinds(report: dict) -> list[tuple[str, int, int | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class CsvProfilerTestCase(unittest.TestCase):
    def test_infers_column_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-31,ann\n"
            "3,4,FALSE,2023-12-01,bob\n"
            "-2,1e2,true,2024-02-29,ann\n"
        )
        report = profile_csv(text)
        by_name = {c["name"]: c for c in report["columns"]}
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["column"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual({n: c["type"] for n, c in by_name.items()}, {
            "id": "int", "price": "float", "active": "bool", "joined": "iso_date", "name": "string",
        })
        self.assertEqual((by_name["id"]["min"], by_name["id"]["max"]), (-2, 3))
        self.assertEqual((by_name["price"]["min"], by_name["price"]["max"]), (2.5, 100.0))
        self.assertEqual((by_name["joined"]["min"], by_name["joined"]["max"]), ("2023-12-01", "2024-02-29"))
        self.assertEqual((by_name["name"]["min"], by_name["name"]["max"]), (None, None))
        self.assertEqual(by_name["name"]["distinct_count"], 2)
        self.assertEqual(by_name["price"]["type_counts"], {"int": 1, "float": 2})
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        report = profile_csv("d\n2024-02-29\n2023-02-29\n2024-13-01\n2024-01-05\n2024-01-06\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual(column["type_counts"], {"iso_date": 3, "string": 2})
        self.assertEqual((column["min"], column["max"]), ("2024-01-05", "2024-02-29"))
        self.assertEqual(kinds(report), [("type_drift", 3, 1), ("type_drift", 4, 1)])

    def test_mixed_types_report_drift_rows(self) -> None:
        text = "age,score\n30,1\n31,x\nabc,2\n32,3.5\n"
        report = profile_csv(text)
        age, score = report["columns"]
        self.assertEqual(age["type"], "int")
        self.assertEqual((age["min"], age["max"]), (30, 32))
        self.assertEqual(score["type"], "float")
        drift = report["anomalies"]
        self.assertEqual(kinds(report), [("type_drift", 3, 2), ("type_drift", 4, 1)])
        self.assertEqual((drift[1]["expected"], drift[1]["found"], drift[1]["value"]), ("int", "string", "abc"))

    def test_null_rates_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n,null\n4,x\n"
        report = profile_csv(text)
        a, b = report["columns"]
        self.assertEqual((a["null_count"], a["null_rate"]), (1, 0.25))
        self.assertEqual((b["null_count"], b["null_rate"]), (3, 0.75))
        self.assertEqual(kinds(report), [("high_null", 1, 2)])
        self.assertEqual(profile_csv(text, high_null_threshold=0.8)["anomalies"], [])

    def test_all_null_column_is_string(self) -> None:
        column = profile_csv("a\n\"\"\nnone\n")["columns"][0]
        self.assertEqual((column["type"], column["null_rate"], column["min"]), ("string", 1.0, None))

    def test_ragged_rows_use_physical_line_numbers(self) -> None:
        text = "a,b,c\n\n1,2,3\n4,5\n\"multi\nline\",6,7,8\n9,10,11\n"
        report = profile_csv(text, delimiter=",")
        self.assertEqual(kinds(report), [("ragged_row", 4, None), ("ragged_row", 5, None), ("type_drift", 5, 1)])
        self.assertEqual([(a["expected"], a["found"]) for a in report["anomalies"][:2]], [(3, 2), (3, 4)])
        c = report["columns"][2]
        self.assertEqual((c["null_count"], c["row_count"]), (1, 4))

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name, id,name,id\n1,a,2,b,3\n")
        self.assertEqual(kinds(report), [
            ("duplicate_header", 1, 3), ("duplicate_header", 1, 4), ("duplicate_header", 1, 5),
        ])
        self.assertEqual([a["first_column"] for a in report["anomalies"]], [1, 2, 1])
        self.assertEqual(len(report["columns"]), 5)

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual((report["row_count"], report["columns"], report["anomalies"]), (0, [], []))
        header_only = profile_csv("a,b\n")
        self.assertEqual(header_only["row_count"], 0)
        self.assertEqual([c["null_rate"] for c in header_only["columns"]], [0.0, 0.0])
        self.assertEqual(header_only["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "int"])
        self.assertEqual(profile_csv("single\nx\n")["dialect"]["delimiter"], ",")

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,2\n2024-01-01,,z\nfoo,,\n"
        first = json.dumps(profile_csv(text), sort_keys=False)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=False))
        self.assertEqual(json.loads(first), profile_csv(text))

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", high_null_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
