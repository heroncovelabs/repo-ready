import unittest

from repo_ready.harness_eval_telemetry_schema_validator import (
    validate_record,
    validate_records,
)


def good(**over: object) -> dict:
    rec = {
        "record_id": "run-1",
        "repo_visibility": "public repo",
        "outcome": "Graded",
        "duration_s": 12.5,
        "turns": 4,
        "cost_known": True,
        "cost_ticks": 100,
    }
    rec.update(over)
    return rec


def fields(rec: object) -> list[str]:
    return [i.field for i in validate_record(rec)]


class TestValidator(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(validate_record(good()), ())
        self.assertEqual(validate_record(good(repo_visibility="private repo")), ())

    def test_unknown_cost_honest(self) -> None:
        self.assertEqual(validate_record(good(cost_known=False, cost_ticks=None)), ())

    def test_unknown_cost_dishonest(self) -> None:
        self.assertEqual(fields(good(cost_known=False, cost_ticks=0)), ["cost_ticks"])

    def test_known_cost_missing(self) -> None:
        self.assertEqual(fields(good(cost_ticks=None)), ["cost_ticks"])

    def test_missing_fields(self) -> None:
        rec = good()
        del rec["turns"]
        del rec["outcome"]
        self.assertEqual(fields(rec), ["outcome", "turns"])

    def test_non_mapping(self) -> None:
        self.assertEqual(fields([1]), [""])

    def test_non_finite(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            self.assertEqual(fields(good(duration_s=bad)), ["duration_s"])
            self.assertEqual(fields(good(cost_ticks=bad)), ["cost_ticks"])

    def test_negative_and_bool_numbers(self) -> None:
        self.assertEqual(fields(good(duration_s=-1)), ["duration_s"])
        self.assertEqual(fields(good(duration_s=True)), ["duration_s"])
        self.assertEqual(fields(good(cost_ticks=True)), ["cost_ticks"])
        self.assertEqual(fields(good(turns=True)), ["turns"])
        self.assertEqual(fields(good(turns=-1)), ["turns"])
        self.assertEqual(fields(good(turns=1.5)), ["turns"])

    def test_enums_and_ids(self) -> None:
        self.assertEqual(fields(good(repo_visibility="open")), ["repo_visibility"])
        self.assertEqual(fields(good(outcome="done")), ["outcome"])
        self.assertEqual(fields(good(record_id="  ")), ["record_id"])
        self.assertEqual(fields(good(record_id=5)), ["record_id"])

    def test_cost_known_type(self) -> None:
        self.assertEqual(fields(good(cost_known="yes")), ["cost_known"])

    def test_batch_deterministic(self) -> None:
        records = [good(), good(turns=-2), "x"]
        res = validate_records(records)
        self.assertFalse(res.valid)
        self.assertEqual(res.records_checked, 3)
        self.assertEqual([(i.index, i.field) for i in res.issues], [(1, "turns"), (2, "")])
        self.assertEqual(res, validate_records(records))

    def test_batch_valid_and_empty(self) -> None:
        self.assertTrue(validate_records([good()]).valid)
        res = validate_records([])
        self.assertTrue(res.valid)
        self.assertEqual(res.records_checked, 0)


if __name__ == "__main__":
    unittest.main()
