import unittest
from decimal import Decimal

from repo_ready.bt_subnet_emission_schedule_validator import (
    COMPONENTS,
    EmissionScheduleError,
    assert_valid_schedule,
    render_report,
    to_percent,
    validate_schedule,
    validate_split,
)


def _split(**overrides: object) -> dict[str, object]:
    split: dict[str, object] = {
        "owner": 18,
        "validator": 41,
        "miner": 41,
        "gamma": 0,
        "recycle": 0,
    }
    split.update(overrides)
    return split


def _codes(issues) -> list[str]:
    return [issue.code for issue in issues]


class TestToPercent(unittest.TestCase):
    def test_accepts_int_decimal_and_float(self) -> None:
        self.assertEqual(to_percent(18), Decimal(18))
        self.assertEqual(to_percent(Decimal("12.5")), Decimal("12.5"))
        self.assertEqual(to_percent(33.3), Decimal("33.3"))

    def test_rejects_bool_and_non_numbers(self) -> None:
        for value in (True, False, "18", None, [18]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                to_percent(value)

    def test_rejects_non_finite(self) -> None:
        for value in (float("nan"), float("inf"), Decimal("NaN"), Decimal("-Infinity")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                to_percent(value)


class TestValidateSplit(unittest.TestCase):
    def test_components_are_fixed(self) -> None:
        self.assertEqual(COMPONENTS, ("owner", "validator", "miner", "gamma", "recycle"))

    def test_valid_integer_split(self) -> None:
        self.assertEqual(validate_split(_split()), ())

    def test_valid_split_using_every_component(self) -> None:
        split = _split(owner=10, validator=30, miner=30, gamma=20, recycle=10)
        self.assertEqual(validate_split(split), ())

    def test_float_shares_sum_exactly(self) -> None:
        split = _split(owner=0.1, validator=0.2, miner=99.7, gamma=0, recycle=0)
        self.assertEqual(validate_split(split), ())
        split = _split(owner=33.3, validator=33.3, miner=33.4, gamma=0, recycle=0)
        self.assertEqual(validate_split(split), ())

    def test_decimal_shares(self) -> None:
        split = _split(owner=Decimal("18.25"), validator=Decimal("40.75"))
        self.assertEqual(validate_split(split), ())

    def test_sum_below_100(self) -> None:
        issues = validate_split(_split(miner=40))
        self.assertEqual(_codes(issues), ["sum_mismatch"])
        self.assertIn("99%", issues[0].message)

    def test_sum_above_100(self) -> None:
        issues = validate_split(_split(recycle=1))
        self.assertEqual(_codes(issues), ["sum_mismatch"])
        self.assertIn("101%", issues[0].message)

    def test_tiny_rounding_drift_is_rejected(self) -> None:
        issues = validate_split(_split(miner=Decimal("41.0000001")))
        self.assertEqual(_codes(issues), ["sum_mismatch"])

    def test_missing_component(self) -> None:
        split = _split()
        del split["gamma"]
        issues = validate_split(split)
        self.assertEqual(_codes(issues), ["missing_component"])
        self.assertEqual(issues[0].component, "gamma")

    def test_unknown_component(self) -> None:
        issues = validate_split(_split(burn=0))
        self.assertEqual(_codes(issues), ["unknown_component"])
        self.assertEqual(issues[0].component, "burn")

    def test_component_names_are_case_sensitive(self) -> None:
        split = _split()
        split["Gamma"] = split.pop("gamma")
        self.assertEqual(
            sorted(_codes(validate_split(split))), ["missing_component", "unknown_component"]
        )

    def test_negative_share(self) -> None:
        issues = validate_split(_split(owner=-2, validator=61))
        self.assertEqual(_codes(issues), ["negative_value"])
        self.assertEqual(issues[0].component, "owner")

    def test_share_above_100(self) -> None:
        issues = validate_split(_split(owner=118, validator=-9, miner=-9))
        self.assertEqual(
            _codes(issues), ["exceeds_total", "negative_value", "negative_value"]
        )

    def test_invalid_values_skip_sum_check(self) -> None:
        issues = validate_split(_split(owner="18", gamma=True, recycle=float("nan")))
        self.assertEqual(_codes(issues), ["invalid_value"] * 3)
        self.assertEqual([i.component for i in issues], ["owner", "gamma", "recycle"])

    def test_non_mapping_split(self) -> None:
        for value in (None, [18, 41, 41, 0, 0], "owner=100"):
            with self.subTest(value=value):
                self.assertEqual(_codes(validate_split(value)), ["invalid_split"])

    def test_entry_index_is_recorded(self) -> None:
        issues = validate_split(_split(miner=0), entry_index=3)
        self.assertEqual(issues[0].entry_index, 3)


class TestValidateSchedule(unittest.TestCase):
    def test_valid_schedule(self) -> None:
        schedule = [
            {"start_block": 0, "split": _split()},
            {"start_block": 7200, "split": _split(miner=31, recycle=10)},
        ]
        report = validate_schedule(schedule)
        self.assertTrue(report.ok)
        self.assertEqual(report.entry_count, 2)
        self.assertEqual(report.issues, ())

    def test_accepts_any_iterable(self) -> None:
        report = validate_schedule(iter([{"start_block": 0, "split": _split()}]))
        self.assertTrue(report.ok)

    def test_empty_schedule(self) -> None:
        report = validate_schedule([])
        self.assertFalse(report.ok)
        self.assertEqual(_codes(report.issues), ["empty_schedule"])

    def test_invalid_schedule_container(self) -> None:
        for value in ("schedule", b"schedule", {"start_block": 0}, 42):
            with self.subTest(value=value):
                report = validate_schedule(value)
                self.assertEqual(_codes(report.issues), ["invalid_schedule"])
                self.assertIsNone(report.issues[0].entry_index)

    def test_invalid_entry(self) -> None:
        report = validate_schedule([("0", _split())])
        self.assertEqual(_codes(report.issues), ["invalid_entry"])

    def test_unknown_entry_field(self) -> None:
        report = validate_schedule([{"start_block": 0, "split": _split(), "note": "x"}])
        self.assertEqual(_codes(report.issues), ["unknown_field"])

    def test_missing_split(self) -> None:
        report = validate_schedule([{"start_block": 0}])
        self.assertEqual(_codes(report.issues), ["invalid_split"])

    def test_invalid_start_blocks(self) -> None:
        for value in (None, -1, 1.5, "0", True):
            with self.subTest(value=value):
                report = validate_schedule([{"start_block": value, "split": _split()}])
                self.assertEqual(_codes(report.issues), ["invalid_start_block"])

    def test_missing_start_block(self) -> None:
        report = validate_schedule([{"split": _split()}])
        self.assertEqual(_codes(report.issues), ["invalid_start_block"])

    def test_start_blocks_must_strictly_increase(self) -> None:
        schedule = [
            {"start_block": 100, "split": _split()},
            {"start_block": 100, "split": _split()},
            {"start_block": 50, "split": _split()},
        ]
        report = validate_schedule(schedule)
        self.assertEqual(
            _codes(report.issues), ["non_increasing_start_block", "non_increasing_start_block"]
        )
        self.assertEqual([i.entry_index for i in report.issues], [1, 2])

    def test_issues_collected_across_entries_in_order(self) -> None:
        schedule = [
            {"start_block": 0, "split": _split(miner=40)},
            {"start_block": 10, "split": _split()},
            {"start_block": 20, "split": _split(gamma=-1, recycle=1)},
        ]
        report = validate_schedule(schedule)
        self.assertEqual(
            [(i.entry_index, i.code) for i in report.issues],
            [(0, "sum_mismatch"), (2, "negative_value")],
        )

    def test_deterministic(self) -> None:
        schedule = [
            {"start_block": 5, "split": _split(owner=None, extra=1)},
            {"start_block": 1, "split": _split(miner=0)},
        ]
        self.assertEqual(validate_schedule(schedule), validate_schedule(schedule))


class TestAssertAndRender(unittest.TestCase):
    def test_assert_valid_returns_report(self) -> None:
        report = assert_valid_schedule([{"start_block": 0, "split": _split()}])
        self.assertTrue(report.ok)

    def test_assert_valid_raises_with_report(self) -> None:
        with self.assertRaises(EmissionScheduleError) as context:
            assert_valid_schedule([{"start_block": 0, "split": _split(owner=19)}])
        self.assertIsInstance(context.exception, ValueError)
        self.assertEqual(_codes(context.exception.report.issues), ["sum_mismatch"])
        self.assertIn("entry 0: [sum_mismatch]", str(context.exception))
        self.assertNotIn("The Ormas team", str(context.exception))

    def test_render_ok_report(self) -> None:
        text = render_report(validate_schedule([{"start_block": 0, "split": _split()}]))
        self.assertEqual(
            text, "Emission schedule OK: 1 entry validated.\n-- The Ormas team"
        )

    def test_render_invalid_report(self) -> None:
        text = render_report(validate_schedule([]))
        self.assertEqual(
            text,
            "Emission schedule invalid: 1 issue(s).\n"
            "  schedule: [empty_schedule] schedule has no entries\n"
            "-- The Ormas team",
        )

    def test_render_unsigned(self) -> None:
        schedule = [{"start_block": 0, "split": _split()}, {"start_block": 1, "split": _split()}]
        text = render_report(validate_schedule(schedule), signed=False)
        self.assertEqual(text, "Emission schedule OK: 2 entries validated.")


if __name__ == "__main__":
    unittest.main()
