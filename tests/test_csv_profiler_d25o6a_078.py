import codecs
import json
import unittest

from repo_ready.csv_profiler_d25o6a_078 import profile_csv


def _kinds(report: dict) -> list[tuple[str, int, int | None]]:
    return [(item["kind"], item["line"], item["column"]) for item in report["anomalies"]]


class TestTypeInference(unittest.TestCase):
    def test_basic_types_and_bounds(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,2.5,true,2024-01-31,alice\n"
            "2,10,no,2023-12-01,bob\n"
            "3,-1e2,YES,2024-02-29,alice\n"
        )
        report = profile_csv(text)
        columns = {column["name"]: column for column in report["columns"]}

        self.assertEqual([column["name"] for column in report["columns"]], report["header"])
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(columns["id"]["inferred_type"], "int")
        self.assertEqual((columns["id"]["min"], columns["id"]["max"]), (1, 3))
        self.assertEqual(columns["price"]["inferred_type"], "float")
        self.assertEqual((columns["price"]["min"], columns["price"]["max"]), (-100.0, 10.0))
        self.assertEqual(columns["active"]["inferred_type"], "bool")
        self.assertEqual((columns["active"]["min"], columns["active"]["max"]), (False, True))
        self.assertEqual(columns["joined"]["inferred_type"], "iso_date")
        self.assertEqual((columns["joined"]["min"], columns["joined"]["max"]), ("2023-12-01", "2024-02-29"))
        self.assertEqual(columns["name"]["inferred_type"], "string")
        self.assertEqual(columns["name"]["distinct_count"], 2)
        self.assertEqual(report["anomalies"], [])

    def test_invalid_iso_dates_are_strings(self) -> None:
        report = profile_csv("d\n2024-01-01\n2024-02-29\n2023-02-29\n20240101\n2024-13-01\n")
        column = report["columns"][0]
        # iso_date and string tie at two cells each; the earlier type wins.
        self.assertEqual(column["inferred_type"], "iso_date")
        self.assertEqual(column["type_counts"], {"int": 1, "iso_date": 2, "string": 2})
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-02-29"))
        self.assertEqual(_kinds(report), [("type_drift", 4, 1), ("type_drift", 5, 1), ("type_drift", 6, 1)])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "a,b\n1,x\n2,y\noops,z\n4.5,7\n"
        report = profile_csv(text)
        first, second = report["columns"]
        self.assertEqual(first["inferred_type"], "float")
        self.assertEqual(first["type_counts"], {"int": 2, "float": 1, "string": 1})
        self.assertEqual((first["min"], first["max"]), (1.0, 4.5))
        self.assertEqual(second["inferred_type"], "string")
        self.assertEqual(_kinds(report), [("type_drift", 4, 1), ("type_drift", 5, 2)])

    def test_nulls_and_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NULL\n,n/a\n4,x\n"
        report = profile_csv(text, null_threshold=0.5)
        first, second = report["columns"]
        self.assertEqual((first["null_count"], first["null_rate"]), (1, 0.25))
        self.assertEqual((second["null_count"], second["null_rate"]), (3, 0.75))
        self.assertEqual(second["distinct_count"], 1)
        self.assertEqual(_kinds(report), [("high_null", 1, 2)])

    def test_all_null_column(self) -> None:
        report = profile_csv("a,b\n1,\n2,\n")
        column = report["columns"][1]
        self.assertEqual(column["inferred_type"], "string")
        self.assertEqual((column["min"], column["max"], column["null_rate"]), (None, None, 1.0))


class TestStructuralAnomalies(unittest.TestCase):
    def test_ragged_rows_use_physical_lines(self) -> None:
        text = 'a,b,c\n1,2,3\n\n4,5\n"multi\nline",8,9\n6,7,8,9\n'
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 4)
        # The multi-line record starts on line 5 and drifts from the int column.
        self.assertEqual(
            _kinds(report),
            [("ragged_row", 4, None), ("type_drift", 5, 1), ("ragged_row", 7, None)],
        )
        # Missing trailing cells count as nulls.
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id, name ,id,name\n1,a,2,b\n")
        self.assertEqual(report["header"], ["id", "name", "id", "name"])
        self.assertEqual(_kinds(report), [("duplicate_header", 1, 3), ("duplicate_header", 1, 4)])
        self.assertEqual([column["index"] for column in report["columns"]], [1, 2, 3, 4])

    def test_header_after_blank_lines(self) -> None:
        report = profile_csv("\n\na,a\n1,2,3\n")
        self.assertEqual(_kinds(report), [("duplicate_header", 3, 2), ("ragged_row", 4, None)])


class TestDialectAndEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", codecs.BOM_UTF8.decode("utf-8")):
            report = profile_csv(text)
            self.assertEqual(report["header"], [])
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([column["null_rate"] for column in report["columns"]], [0.0, 0.0])
        self.assertEqual(report["anomalies"], [])

    def test_sniffs_semicolon_delimiter(self) -> None:
        report = profile_csv("a;b\n1;2\n3;4\n")
        self.assertEqual(report["dialect"], {"delimiter": ";", "quotechar": '"'})
        self.assertEqual(report["header"], ["a", "b"])

    def test_explicit_delimiter_and_bom(self) -> None:
        text = codecs.BOM_UTF8.decode("utf-8") + "a|b\n1|2\n"
        report = profile_csv(text, delimiter="|")
        self.assertEqual(report["header"], ["a", "b"])

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "a,a,c\n1,2024-01-01,\nx,2,3,4\n1e999,true,\n"
        first = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        second = json.dumps(profile_csv(text), sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
