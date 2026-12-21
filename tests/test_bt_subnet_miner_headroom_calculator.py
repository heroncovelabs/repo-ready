import unittest
from decimal import Decimal

from repo_ready.bt_subnet_miner_headroom_calculator import (
    HeadroomPolicy,
    MinerHistory,
    calculate_headroom,
    render_headroom_markdown,
)


def history(**overrides: object) -> MinerHistory:
    values: dict[str, object] = {
        "repo_visibility": "public",
        "window_days": 7,
        "settled_claims": 70,
        "accepted_claims": 63,
        "mean_hours_to_settle": "6",
    }
    values.update(overrides)
    return MinerHistory(**values)


def limits(result: object) -> tuple[str, int, int]:
    return (result.status, result.recommended_concurrency, result.daily_claim_cap)


class TestMinerHistory(unittest.TestCase):
    def test_normalizes_hours(self) -> None:
        self.assertEqual(history(mean_hours_to_settle=6).mean_hours_to_settle, Decimal("6"))

    def test_rejects_wrong_types(self) -> None:
        for name, bad in (
            ("repo_visibility", None),
            ("window_days", 7.0),
            ("settled_claims", True),
            ("mean_hours_to_settle", 6.0),
        ):
            with self.subTest(name=name), self.assertRaises(TypeError):
                history(**{name: bad})

    def test_rejects_bad_values(self) -> None:
        for name, bad in (
            ("repo_visibility", "internal"),
            ("window_days", 0),
            ("settled_claims", -1),
            ("accepted_claims", 71),
            ("in_flight_claims", -1),
            ("claimed_today", -1),
            ("mean_hours_to_settle", "0"),
            ("mean_hours_to_settle", "-1"),
            ("mean_hours_to_settle", "NaN"),
            ("mean_hours_to_settle", "abc"),
            ("mean_hours_to_settle", "1e999999999"),
            ("mean_hours_to_settle", "1e-999999999"),
        ):
            with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                history(**{name: bad})


class TestHeadroomPolicy(unittest.TestCase):
    def test_rejects_bad_values(self) -> None:
        for overrides in (
            {"min_settled_claims": 0},
            {"probation_daily_claims": 0},
            {"max_concurrency": 0},
            {"max_daily_claims": 0},
            {"probation_daily_claims": 3, "max_daily_claims": 2},
            {"acceptance_floor": "0.9"},
            {"acceptance_floor": "0", "target_acceptance_rate": "0"},
            {"target_acceptance_rate": "1.1"},
            {"growth_factor": "0.9"},
            {"growth_factor": "11"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                HeadroomPolicy(**overrides)

    def test_rejects_float_rate(self) -> None:
        with self.assertRaises(TypeError):
            HeadroomPolicy(acceptance_floor=0.5)


class TestCalculateHeadroom(unittest.TestCase):
    def test_expand(self) -> None:
        result = calculate_headroom(history())
        # floor(10 * 1.25) = 12 per day; ceil(12 * 6 / 24) = 3 at once.
        self.assertEqual(limits(result), ("expand", 3, 12))
        self.assertEqual(result.settled_per_day, Decimal("10.0000"))
        self.assertEqual(result.acceptance_rate, Decimal("0.9000"))
        self.assertEqual(result.claimable_now, 3)

    def test_target_boundary_expands(self) -> None:
        self.assertEqual(calculate_headroom(history(accepted_claims=56)).status, "expand")

    def test_reduce_scales_by_acceptance(self) -> None:
        result = calculate_headroom(history(accepted_claims=42))
        # 10 * (0.6 / 0.8) = 7.5, rounded down.
        self.assertEqual(limits(result), ("reduce", 2, 7))

    def test_floor_boundary(self) -> None:
        self.assertEqual(calculate_headroom(history(accepted_claims=35)).status, "reduce")
        result = calculate_headroom(history(accepted_claims=34))
        self.assertEqual(limits(result), ("restricted", 1, 1))

    def test_probation_boundary(self) -> None:
        short = history(settled_claims=4, accepted_claims=4)
        self.assertEqual(limits(calculate_headroom(short)), ("probation", 1, 1))
        enough = history(settled_claims=5, accepted_claims=5)
        self.assertEqual(calculate_headroom(enough).status, "expand")

    def test_no_history(self) -> None:
        result = calculate_headroom(history(settled_claims=0, accepted_claims=0))
        self.assertEqual(limits(result), ("probation", 1, 1))
        self.assertIsNone(result.acceptance_rate)

    def test_low_throughput_keeps_at_least_one(self) -> None:
        result = calculate_headroom(history(window_days=100, settled_claims=5, accepted_claims=5))
        self.assertEqual(limits(result), ("expand", 1, 1))

    def test_policy_maximums(self) -> None:
        busy = history(settled_claims=7000, accepted_claims=7000, mean_hours_to_settle="24")
        self.assertEqual(limits(calculate_headroom(busy)), ("expand", 8, 50))

    def test_concurrency_never_exceeds_daily_cap(self) -> None:
        result = calculate_headroom(history(mean_hours_to_settle="240"), HeadroomPolicy(
            max_concurrency=100,
        ))
        self.assertEqual(result.recommended_concurrency, result.daily_claim_cap)

    def test_exact_arithmetic_at_whole_number(self) -> None:
        result = calculate_headroom(
            history(window_days=3, settled_claims=30, accepted_claims=30),
            HeadroomPolicy(growth_factor="1.1"),
        )
        self.assertEqual(result.daily_claim_cap, 11)

    def test_current_load_limits_claimable(self) -> None:
        result = calculate_headroom(history(in_flight_claims=1, claimed_today=11))
        self.assertEqual(
            (result.available_slots, result.remaining_today, result.claimable_now), (2, 1, 1)
        )

    def test_overloaded_lane_is_not_negative(self) -> None:
        result = calculate_headroom(history(in_flight_claims=9, claimed_today=99))
        self.assertEqual(
            (result.available_slots, result.remaining_today, result.claimable_now), (0, 0, 0)
        )

    def test_to_dict_and_determinism(self) -> None:
        result = calculate_headroom(history())
        self.assertEqual(result, calculate_headroom(history()))
        self.assertEqual(result.to_dict()["acceptance_rate"], "0.9000")
        self.assertEqual(result.to_dict()["daily_claim_cap"], 12)


class TestRenderHeadroomMarkdown(unittest.TestCase):
    def test_renders_lane_and_signature(self) -> None:
        for visibility in ("public", "private"):
            with self.subTest(visibility=visibility):
                text = render_headroom_markdown(
                    calculate_headroom(history(repo_visibility=visibility))
                )
                self.assertIn(f"| Lane | {visibility} repo |", text)
                self.assertIn("| Graded acceptance rate | 90.00% |", text)
                self.assertIn("| Daily claim cap | 12 |", text)
                self.assertTrue(text.endswith("\nThe Ormas team\n"))

    def test_renders_missing_rate(self) -> None:
        text = render_headroom_markdown(
            calculate_headroom(history(settled_claims=0, accepted_claims=0))
        )
        self.assertIn("| Graded acceptance rate | n/a |", text)


if __name__ == "__main__":
    unittest.main()
