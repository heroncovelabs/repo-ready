import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.bt_subnet_weight_vector_normalizer import (
    U16_MAX,
    WeightNormalizationError,
    WeightVector,
    normalize_weights,
)


class TestNormalizeWeights(unittest.TestCase):
    def test_single_miner_gets_full_target(self) -> None:
        vector = normalize_weights({7: 0.25})
        self.assertEqual(vector, WeightVector(uids=(7,), weights=(U16_MAX,)))

    def test_proportional_split_is_exact(self) -> None:
        vector = normalize_weights({0: 1, 1: 2}, target_sum=300)
        self.assertEqual(vector.as_dict(), {0: 100, 1: 200})

    def test_sum_is_always_exact(self) -> None:
        rewards = {uid: (uid * 37) % 11 + 0.1 for uid in range(256)}
        vector = normalize_weights(rewards)
        self.assertEqual(vector.total, U16_MAX)
        self.assertTrue(all(0 <= w <= U16_MAX for w in vector.weights))

    def test_ties_break_towards_lower_uid(self) -> None:
        vector = normalize_weights({5: 1, 2: 1, 9: 1}, target_sum=100)
        self.assertEqual(vector.uids, (2, 5, 9))
        self.assertEqual(vector.weights, (34, 33, 33))

    def test_largest_remainder_wins_before_uid(self) -> None:
        # Exact shares: 0 -> 1.5, 1 -> 3.5, 2 -> 5.0 with target 10.
        # Remainders tie at 0.5, so uid 0 receives the leftover unit.
        vector = normalize_weights({0: 3, 1: 7, 2: 10}, target_sum=10)
        self.assertEqual(vector.as_dict(), {0: 2, 1: 3, 2: 5})
        # Exact shares: 0 -> 0.4, 1 -> 1.6 with target 2; uid 1 has larger remainder.
        vector = normalize_weights({0: 1, 1: 4}, target_sum=2)
        self.assertEqual(vector.as_dict(), {0: 0, 1: 2})

    def test_input_order_does_not_matter(self) -> None:
        forward = normalize_weights([(1, 1), (2, 1), (3, 1)])
        backward = normalize_weights([(3, 1), (2, 1), (1, 1)])
        self.assertEqual(forward, backward)
        self.assertEqual(forward.weights, (21845, 21845, 21845))

    def test_zero_reward_miners_are_kept(self) -> None:
        vector = normalize_weights({0: 0, 1: 5, 2: 0})
        self.assertEqual(vector.as_dict(), {0: 0, 1: U16_MAX, 2: 0})

    def test_scale_invariance(self) -> None:
        small = normalize_weights({0: 1, 1: 2, 2: 3})
        large = normalize_weights({0: 1000, 1: 2000, 2: 3000})
        self.assertEqual(small, large)

    def test_mixed_numeric_types(self) -> None:
        vector = normalize_weights(
            {0: Fraction(1, 4), 1: Decimal("0.25"), 2: 0.25, 3: 0}, target_sum=3
        )
        self.assertEqual(vector.as_dict(), {0: 1, 1: 1, 2: 1, 3: 0})

    def test_float_rounding_does_not_leak(self) -> None:
        vector = normalize_weights({0: 0.1, 1: 0.2, 2: 0.3})
        self.assertEqual(vector.total, U16_MAX)
        self.assertEqual(vector.weights, (10923, 21845, 32767))

    def test_repeated_calls_are_deterministic(self) -> None:
        rewards = {uid: 1 / (uid + 1) for uid in range(64)}
        self.assertEqual(normalize_weights(rewards), normalize_weights(rewards))


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, rewards: object, target_sum: object = U16_MAX) -> None:
        with self.assertRaises(WeightNormalizationError):
            normalize_weights(rewards, target_sum=target_sum)  # type: ignore[arg-type]

    def test_empty_rewards(self) -> None:
        self.assert_rejected({})
        self.assert_rejected([])

    def test_all_zero_rewards(self) -> None:
        self.assert_rejected({0: 0, 1: 0.0})

    def test_negative_reward(self) -> None:
        self.assert_rejected({0: 1, 1: -0.5})

    def test_non_finite_rewards(self) -> None:
        self.assert_rejected({0: float("nan")})
        self.assert_rejected({0: float("inf")})
        self.assert_rejected({0: Decimal("NaN")})
        self.assert_rejected({0: Decimal("-Infinity")})

    def test_non_numeric_rewards(self) -> None:
        self.assert_rejected({0: "1"})
        self.assert_rejected({0: None})
        self.assert_rejected({0: True})

    def test_invalid_uids(self) -> None:
        self.assert_rejected({-1: 1})
        self.assert_rejected({U16_MAX + 1: 1})
        self.assert_rejected({"0": 1})
        self.assert_rejected({True: 1})

    def test_duplicate_uids(self) -> None:
        self.assert_rejected([(1, 1), (1, 2)])

    def test_malformed_pairs(self) -> None:
        self.assert_rejected([(1,)])
        self.assert_rejected([[1, 2]])

    def test_invalid_target_sum(self) -> None:
        self.assert_rejected({0: 1}, target_sum=0)
        self.assert_rejected({0: 1}, target_sum=U16_MAX + 1)
        self.assert_rejected({0: 1}, target_sum=1.0)
        self.assert_rejected({0: 1}, target_sum=True)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(WeightNormalizationError, ValueError))


if __name__ == "__main__":
    unittest.main()
