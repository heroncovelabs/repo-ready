import json
import unittest

from repo_ready.csv_profiler_d25o5_103 import profile_csv


def _kinds(report: dict) -> list[tuple[str, int, str | None]]:
    return [(a["kind"], a["line"], a["column"]) for a in report["anomalies"]]


class TestColumnSchema(unittest.TestCase):
    def test_infers_each_type_with_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "3,1.5,true,2024-02-29,bob\n"
            "1,2,False,2023-12-31,alice\n"
            "2,-0.25,TRUE,2024-01-15,carol\n"
        )
        columns = {c["name"]: c for c in profile_csv(text)["columns"]}
        self.assertEqual([c["type"] for c in columns.values()], ["int", "float", "bool", "iso_date", "string"])
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-0.25, 2.0))
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual((columns["joined"]["min"], columns["joined"]["max"]), ("2023-12-31", "2024-02-29"))
        self.assertEqual((columns["name"]["min"], columns["name"]["max"]), ("alice", "carol"))

    def test_null_rates_and_distinct_counts(self) -> None:
        text = "a,b\n1,x\n1,\n,NULL\n2,x\n"
        report = profile_csv(text, null_threshold=0.9)
        a, b = report["columns"]
        self.assertEqual(report["row_count"], 4)
        self.assertEqual((a["null_count"], a["null_rate"], a["distinct_count"]), (1, 0.25, 2))
        self.assertEqual((b["null_count"], b["null_rate"], b["distinct_count"]), (2, 0.5, 1))

    def test_iso_dates_must_be_valid_calendar_dates(self) -> None:
        text = "d\n2024-01-01\n2023-02-29\n2024-13-01\n2024-06-30\n2024-03-03\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-06-30"))
        self.assertEqual(_kinds(report), [("type_drift", 3, "d"), ("type_drift", 4, "d")])
        self.assertEqual(report["anomalies"][0]["found"], "string")

    def test_ints_and_floats_mix_into_float(self) -> None:
        column = profile_csv("n\n1\n2.5\n1e3\n")["columns"][0]
        self.assertEqual((column["type"], column["min"], column["max"]), ("float", 1.0, 1000.0))

    def test_nan_and_infinity_are_strings(self) -> None:
        column = profile_csv("n\nnan\ninf\n")["columns"][0]
        self.assertEqual(column["type"], "string")


class TestAnomalies(unittest.TestCase):
    def test_mixed_types_report_type_drift_lines(self) -> None:
        text = "qty,flag\n1,true\n2,false\nlots,true\n4,7\n"
        report = profile_csv(text)
        self.assertEqual([c["type"] for c in report["columns"]], ["int", "bool"])
        self.assertEqual(report["columns"][0]["max"], 4)
        self.assertEqual(_kinds(report), [("type_drift", 4, "qty"), ("type_drift", 5, "flag")])
        drift = report["anomalies"][0]
        self.assertEqual((drift["expected"], drift["found"], drift["value"]), ("int", "string", "lots"))

    def test_ragged_rows_use_record_start_lines(self) -> None:
        text = 'a,b,c\nx,2,3\n\ny,5\n"multi\nline",2,3,4\nz,8,9\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        self.assertEqual(_kinds(report), [("ragged_row", 4, None), ("ragged_row", 5, None)])
        self.assertEqual([(a["expected"], a["found"]) for a in report["anomalies"]], [(3, 2), (3, 4)])
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name,id,name,x\n1,a,2,b,c\n")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "x"])
        self.assertEqual(_kinds(report), [("duplicate_header", 2, "id"), ("duplicate_header", 2, "name")])
        self.assertEqual([a["positions"] for a in report["anomalies"]], [[1, 3], [2, 4]])

    def test_high_null_columns_list_null_lines(self) -> None:
        text = "a,b\n1,\n2,n/a\n3,x\n"
        report = profile_csv(text)
        self.assertEqual(_kinds(report), [("high_null", 1, "b")])
        anomaly = report["anomalies"][0]
        self.assertEqual((anomaly["null_rate"], anomaly["null_lines"]), (0.666667, [2, 3]))
        self.assertEqual(profile_csv(text, null_threshold=0.7)["anomalies"], [])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "\N{BYTE ORDER MARK}"):
            report = profile_csv(text)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertEqual((report["row_count"], report["header_line"]), (0, None))

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([(c["type"], c["null_rate"], c["min"]) for c in report["columns"]], [("string", 0.0, None)] * 2)
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_delimiter(self) -> None:
        report = profile_csv("a;b\n1;x\n2;y\n")
        self.assertEqual(report["dialect"], {"delimiter": ";"})
        self.assertEqual([c["name"] for c in report["columns"]], ["a", "b"])
        self.assertEqual(profile_csv("a\n1\n")["dialect"], {"delimiter": ","})

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "z,a,z\n1,,x\n2,,y,extra\nno,,z\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, json.dumps(profile_csv(text), sort_keys=True))
        report = json.loads(first)
        self.assertEqual([c["index"] for c in report["columns"]], [1, 2, 3])
        self.assertEqual(
            _kinds(report),
            [
                ("duplicate_header", 1, "z"),
                ("high_null", 1, "a"),
                ("ragged_row", 3, None),
                ("type_drift", 4, "z"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
