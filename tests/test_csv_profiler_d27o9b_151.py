import json
import unittest

from repo_ready.csv_profiler_d27o9b_151 import classify_value, profile_csv


def _kinds(report: dict) -> list[str]:
    return [anomaly["kind"] for anomaly in report["anomalies"]]


def _column(report: dict, name: str) -> dict:
    return next(column for column in report["columns"] if column["name"] == name)


class ClassifyValueTests(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_value(" -42 "), "int")
        self.assertEqual(classify_value("3.5"), "float")
        self.assertEqual(classify_value("1e-3"), "float")
        self.assertEqual(classify_value("TRUE"), "bool")
        self.assertEqual(classify_value("2024-02-29"), "iso_date")
        self.assertEqual(classify_value("2023-02-29"), "string")
        self.assertEqual(classify_value("nan"), "string")
        self.assertEqual(classify_value("hello"), "string")

    def test_null_tokens(self) -> None:
        for token in ("", "  ", "NA", "n/a", "null", "None"):
            self.assertIsNone(classify_value(token), token)


class ProfileTests(unittest.TestCase):
    def test_types_bounds_and_stats(self) -> None:
        text = (
            "id,price,active,joined,name\n"
            "1,9.5,true,2024-01-05,ann\n"
            "2,10,false,2023-12-31,bob\n"
            "3,,true,2024-03-01,ann\n"
        )
        report = profile_csv(text)
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 5)
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "price", "active", "joined", "name"])
        self.assertEqual([c["position"] for c in report["columns"]], [1, 2, 3, 4, 5])
        self.assertEqual(
            [c["type"] for c in report["columns"]], ["int", "float", "bool", "iso_date", "string"]
        )

        ids = _column(report, "id")
        self.assertEqual((ids["min"], ids["max"]), (1, 3))
        self.assertEqual(ids["distinct_count"], 3)

        price = _column(report, "price")
        self.assertEqual((price["min"], price["max"]), (9.5, 10.0))
        self.assertEqual(price["null_count"], 1)
        self.assertAlmostEqual(price["null_rate"], 0.333333)

        active = _column(report, "active")
        self.assertEqual((active["min"], active["max"]), (False, True))

        joined = _column(report, "joined")
        self.assertEqual((joined["min"], joined["max"]), ("2023-12-31", "2024-03-01"))

        name = _column(report, "name")
        self.assertEqual(name["distinct_count"], 2)
        self.assertEqual((name["min"], name["max"]), ("ann", "bob"))
        self.assertEqual(report["anomalies"], [])

    def test_mixed_types_report_drift_lines(self) -> None:
        text = "qty,label\n1,a\n2,b\nmany,c\n4,7\n5.5,d\n"
        report = profile_csv(text)
        qty = _column(report, "qty")
        self.assertEqual(qty["type"], "float")
        self.assertEqual(qty["type_counts"], {"int": 3, "float": 1, "bool": 0, "iso_date": 0, "string": 1})
        self.assertEqual((qty["min"], qty["max"]), (1.0, 5.5))
        self.assertEqual(_column(report, "label")["type"], "string")
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual(len(drift), 1)
        self.assertEqual(drift[0]["line"], 4)
        self.assertEqual(drift[0]["column"], "qty")
        self.assertEqual(drift[0]["position"], 1)
        self.assertEqual((drift[0]["expected"], drift[0]["actual"], drift[0]["value"]), ("float", "string", "many"))

    def test_drift_against_date_column(self) -> None:
        text = "day\n2024-01-01\n2024-01-02\n2024-13-01\n"
        report = profile_csv(text)
        day = _column(report, "day")
        self.assertEqual(day["type"], "iso_date")
        self.assertEqual((day["min"], day["max"]), ("2024-01-01", "2024-01-02"))
        self.assertEqual([(a["kind"], a["line"]) for a in report["anomalies"]], [("type_drift", 4)])

    def test_ragged_rows(self) -> None:
        text = "a,b,c\n1,2,3\n4,5\n\n6,7,8,9\n"
        report = profile_csv(text)
        ragged = [a for a in report["anomalies"] if a["kind"] == "ragged_row"]
        self.assertEqual(
            [(a["line"], a["expected"], a["actual"]) for a in ragged], [(3, 3, 2), (5, 3, 4)]
        )
        self.assertEqual(report["row_count"], 3)
        self.assertEqual(_column(report, "c")["null_count"], 1)

    def test_multiline_quoted_field_keeps_start_line(self) -> None:
        text = 'id,note\n1,"first\nsecond"\nx,ok\n2,fine\n'
        report = profile_csv(text)
        drift = [a for a in report["anomalies"] if a["kind"] == "type_drift"]
        self.assertEqual([a["line"] for a in drift], [4])

    def test_duplicate_headers(self) -> None:
        text = "id,name,id,name,x\n1,a,2,b,c\n"
        report = profile_csv(text)
        dups = [a for a in report["anomalies"] if a["kind"] == "duplicate_header"]
        self.assertEqual(
            [(a["column"], a["positions"], a["line"]) for a in dups],
            [("id", [1, 3], 1), ("name", [2, 4], 1)],
        )
        self.assertEqual([c["name"] for c in report["columns"]], ["id", "name", "id", "name", "x"])

    def test_high_null_columns(self) -> None:
        text = "a,b\n1,\n2,NA\n3,x\n4,\n"
        report = profile_csv(text)
        high = [a for a in report["anomalies"] if a["kind"] == "high_null"]
        self.assertEqual(len(high), 1)
        self.assertEqual(high[0]["column"], "b")
        self.assertEqual(high[0]["null_rate"], 0.75)
        self.assertEqual(high[0]["lines"], [2, 3, 5])
        self.assertEqual(_kinds(profile_csv(text, null_threshold=0.8)), [])

    def test_anomaly_order(self) -> None:
        text = "n,n\n\n1,2,3\nz,\n"
        report = profile_csv(text)
        self.assertEqual(
            [(a["kind"], a.get("line")) for a in report["anomalies"]],
            [("duplicate_header", 1), ("ragged_row", 3), ("type_drift", 4), ("high_null", None)],
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n"):
            report = profile_csv(text)
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["columns"], [])
            self.assertEqual(report["anomalies"], [])
            self.assertIsNone(report["dialect"]["header_line"])

    def test_header_only(self) -> None:
        report = profile_csv("a,b\n")
        self.assertEqual(report["row_count"], 0)
        self.assertEqual([c["type"] for c in report["columns"]], ["string", "string"])
        self.assertEqual([c["null_rate"] for c in report["columns"]], [0.0, 0.0])
        self.assertEqual([(c["min"], c["max"]) for c in report["columns"]], [(None, None), (None, None)])
        self.assertEqual(report["anomalies"], [])

    def test_delimiter_detection(self) -> None:
        report = profile_csv("a;b\n1;2\n")
        self.assertEqual(report["dialect"]["delimiter"], ";")
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(profile_csv("a\tb\n1\t2\n")["dialect"]["delimiter"], "\t")
        self.assertEqual(profile_csv("only\n1\n")["dialect"]["delimiter"], ",")
        self.assertEqual(profile_csv("a;b\n", delimiter=",")["column_count"], 1)

    def test_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            profile_csv("a\n1\n", null_threshold=1.5)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        text = "id,id,when\n1,x,2024-01-01\n2,,\nq,y,2024-01-02,extra\n"
        first = json.dumps(profile_csv(text), sort_keys=True)
        second = json.dumps(profile_csv(text), sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), profile_csv(text))


if __name__ == "__main__":
    unittest.main()
