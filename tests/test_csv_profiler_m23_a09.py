import json
import unittest

from repo_ready.csv_profiler_m23_a09 import classify_value, profile_csv


def column(report: dict, name: str) -> dict:
    return next(col for col in report["columns"] if col["name"] == name)


def anomalies_of(report: dict, kind: str) -> list[dict]:
    return [item for item in report["anomalies"] if item["kind"] == kind]


class ClassifyValueTests(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value(" 42 "), "int")
        self.assertEqual(classify_value("-3.5e2"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("1e999"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_null_tokens(self) -> None:
        for token in ("", "  ", "NA", "n/a", "null", "None"):
            self.assertIsNone(classify_value(token), token)


class ProfileCsvTests(unittest.TestCase):
    def test_mixed_types(self) -> None:
        text = (
            "id,score,active,label\n"
            "1,2.5,true,a\n"
            "2,3,false,b\n"
            "3,-1.25,TRUE,a\n"
        )
        report = profile_csv(text)
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "score", "active", "label"])
        self.assertEqual([col["index"] for col in report["columns"]], [0, 1, 2, 3])
        self.assertEqual(
            column(report, "id"),
            {
                "index": 0,
                "name": "id",
                "type": "int",
                "null_count": 0,
                "null_rate": 0.0,
                "distinct_count": 3,
                "min": 1,
                "max": 3,
            },
        )
        score = column(report, "score")
        self.assertEqual((score["type"], score["min"], score["max"]), ("float", -1.25, 3.0))
        active = column(report, "active")
        self.assertEqual((active["type"], active["min"], active["max"]), ("bool", False, True))
        label = column(report, "label")
        self.assertEqual((label["type"], label["distinct_count"]), ("string", 2))
        self.assertEqual((label["min"], label["max"]), ("a", "b"))
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["anomalies"], [])

    def test_type_drift_lines(self) -> None:
        text = "n,s\n1,x\n2,y\n\nabc,z\n4,7\n"
        report = profile_csv(text)
        self.assertEqual(column(report, "n")["type"], "int")
        self.assertEqual(column(report, "n")["max"], 4)
        self.assertEqual(column(report, "s")["type"], "string")
        drift = anomalies_of(report, "type_drift")
        self.assertEqual(len(drift), 1)
        self.assertEqual((drift[0]["column"], drift[0]["lines"]), (0, [5]))

    def test_tied_kinds_fall_back_to_string(self) -> None:
        report = profile_csv("v\n1\nx\n")
        self.assertEqual(column(report, "v")["type"], "string")
        self.assertEqual(anomalies_of(report, "type_drift"), [])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = anomalies_of(report, "ragged_row")
        self.assertEqual([item["lines"] for item in ragged], [[3], [4]])
        self.assertEqual(ragged[0]["message"], "expected 3 fields, found 2")
        self.assertEqual(column(report, "c")["null_count"], 1)

    def test_multiline_record_reports_start_line(self) -> None:
        text = 'a,b\n1,"x\ny"\n2\n'
        report = profile_csv(text)
        self.assertEqual(anomalies_of(report, "ragged_row")[0]["lines"], [4])

    def test_duplicate_headers(self) -> None:
        report = profile_csv("\nid,name, id\n1,a,2\n")
        self.assertEqual(report["header_line"], 2)
        dupes = anomalies_of(report, "duplicate_header")
        self.assertEqual(len(dupes), 1)
        self.assertEqual(
            (dupes[0]["name"], dupes[0]["column"], dupes[0]["lines"]), ("id", 0, [2])
        )
        self.assertEqual([col["name"] for col in report["columns"]], ["id", "name", "id"])
        self.assertEqual(report["columns"][2]["min"], 2)

    def test_high_null_column(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n"
        report = profile_csv(text)
        high = anomalies_of(report, "high_null")
        self.assertEqual(len(high), 1)
        self.assertEqual((high[0]["column"], high[0]["lines"]), (1, [2, 3]))
        self.assertEqual(column(report, "b")["null_rate"], 0.666667)
        self.assertEqual(anomalies_of(profile_csv(text, high_null_threshold=0.7), "high_null"), [])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n"):
            report = profile_csv(text)
            self.assertEqual(report["header_line"], None)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual(
            [(col["type"], col["null_rate"], col["min"]) for col in report["columns"]],
            [("string", 0.0, None), ("string", 0.0, None)],
        )
        self.assertEqual(report["anomalies"], [])

    def test_iso_dates(self) -> None:
        text = "day\n2024-03-01\n2023-12-31\n2024-01-15\nnot-a-date\n"
        report = profile_csv(text)
        day = column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2023-12-31", "2024-03-01"))
        self.assertEqual(anomalies_of(report, "type_drift")[0]["lines"], [5])

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(len(report["columns"]), 2)
        tab = profile_csv("a\tb\n1\t2\n")
        self.assertEqual(tab["dialect"]["delimiter"], "\t")
        forced = profile_csv("a;b\n1;2\n", delimiter=",")
        self.assertEqual([col["name"] for col in forced["columns"]], ["a;b"])

    def test_crlf_line_numbers(self) -> None:
        report = profile_csv("a,b\r\n1,2\r\n3\r\n")
        self.assertEqual(anomalies_of(report, "ragged_row")[0]["lines"], [3])

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "x,x,y\n1,a\n,b,2024-01-01\nz,,\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        report = profile_csv(text)
        self.assertEqual(json.loads(json.dumps(report)), report)
        lines = [item["lines"][0] for item in report["anomalies"]]
        self.assertEqual(lines, sorted(lines))


if __name__ == "__main__":
    unittest.main()
