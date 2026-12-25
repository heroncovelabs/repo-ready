import json
import unittest

from repo_ready.csv_profiler_d25o1_183 import classify_value, profile_csv


def _kinds(report: dict, kind: str) -> list[dict]:
    return [anomaly for anomaly in report["anomalies"] if anomaly["kind"] == kind]


class TestClassifyValue(unittest.TestCase):
    def test_scalar_types(self) -> None:
        cases = {
            "42": "int",
            "-7": "int",
            "3.5": "float",
            "1e3": "float",
            ".5": "float",
            "TRUE": "bool",
            "false": "bool",
            "2024-02-29": "iso_date",
            "2023-02-29": "string",
            "2024-1-2": "string",
            "nan": "string",
            "hello": "string",
            "": "null",
            " NA ": "null",
            "null": "null",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(classify_value(raw), expected)


class TestTypeInference(unittest.TestCase):
    def test_column_profiles(self) -> None:
        text = "id,score,active,joined,name\n1,2.5,true,2024-01-05,bob\n2,3,false,2023-12-31,amy\n3,,true,2024-03-01,bob\n"
        columns = profile_csv(text)["columns"]
        self.assertEqual([column["name"] for column in columns], ["id", "score", "active", "joined", "name"])
        self.assertEqual([column["type"] for column in columns], ["int", "float", "bool", "iso_date", "string"])
        id_column, score, active, joined, name = columns
        self.assertEqual((id_column["min"], id_column["max"]), (1, 3))
        self.assertEqual((score["min"], score["max"]), (2.5, 3.0))
        self.assertEqual((score["null_count"], score["null_rate"]), (1, 0.333333))
        self.assertEqual((active["min"], active["max"]), (False, True))
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("amy", "bob"))

    def test_iso_dates_and_invalid_date_drift(self) -> None:
        report = profile_csv("day\n2024-02-29\n2024-01-01\n2024-02-30\n")
        column = report["columns"][0]
        self.assertEqual(column["type"], "iso_date")
        self.assertEqual((column["min"], column["max"]), ("2024-01-01", "2024-02-29"))
        drift = _kinds(report, "type_drift")
        self.assertEqual([anomaly["lines"] for anomaly in drift], [[4]])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "value\n1\n2\noops\n3\n2024-01-01\n"
        report = profile_csv(text)
        column = report["columns"][0]
        self.assertEqual(column["type"], "int")
        self.assertEqual(column["type_counts"], {"int": 3, "iso_date": 1, "string": 1})
        self.assertEqual((column["min"], column["max"]), (1, 3))
        drift = _kinds(report, "type_drift")
        self.assertEqual([anomaly["lines"] for anomaly in drift], [[4], [6]])
        self.assertEqual(drift[0]["column"], "value")

    def test_ints_widen_to_float_without_drift(self) -> None:
        report = profile_csv("x\n1\n2.5\n3\n")
        self.assertEqual(report["columns"][0]["type"], "float")
        self.assertEqual(report["anomalies"], [])


class TestAnomalies(unittest.TestCase):
    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = _kinds(report, "ragged_row")
        self.assertEqual([anomaly["lines"] for anomaly in ragged], [[3], [5]])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(report["columns"][2]["null_count"], 1)

    def test_duplicate_headers(self) -> None:
        report = profile_csv("id,name,id,name\n1,a,2,b\n")
        duplicates = _kinds(report, "duplicate_header")
        self.assertEqual([(d["column_index"], d["column"], d["lines"]) for d in duplicates], [(2, "id", [1]), (3, "name", [1])])
        self.assertEqual([column["index"] for column in report["columns"]], [0, 1, 2, 3])

    def test_high_null_columns(self) -> None:
        report = profile_csv("a,b\n1,\n2,NA\n3,x\n", null_threshold=0.5)
        high_null = _kinds(report, "high_null")
        self.assertEqual(len(high_null), 1)
        self.assertEqual((high_null[0]["column"], high_null[0]["lines"]), ("b", [2, 3]))

    def test_line_numbers_follow_multiline_fields_and_header_offset(self) -> None:
        text = '\n\nname,n\n"two\nlines",1\nx,y\n'
        report = profile_csv(text)
        self.assertEqual(report["header_line"], 3)
        self.assertEqual([anomaly["lines"] for anomaly in _kinds(report, "type_drift")], [[6]])


class TestReport(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                report = profile_csv(text)
                self.assertEqual(report["columns"], [])
                self.assertEqual(report["anomalies"], [])
                self.assertEqual(report["row_count"], 0)
                self.assertIsNone(report["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([(c["type"], c["null_rate"], c["min"]) for c in report["columns"]], [("string", 0.0, None)] * 2)

    def test_dialect_sniffing_and_override(self) -> None:
        self.assertEqual(profile_csv("a;b\n1;2\n3;4\n")["dialect"]["delimiter"], ";")
        report = profile_csv("a|b\n1|2\n", delimiter="|")
        self.assertEqual(report["dialect"]["delimiter"], "|")
        self.assertEqual([column["name"] for column in report["columns"]], ["a", "b"])

    def test_deterministic_and_json_serializable(self) -> None:
        text = "id,id,v\n1,2,x\n2,3\noops,4,\n"
        first = json.dumps(profile_csv(text))
        self.assertEqual(first, json.dumps(profile_csv(text)))
        lines = [anomaly["lines"][0] for anomaly in json.loads(first)["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
