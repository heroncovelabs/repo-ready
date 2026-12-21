import json
import math
import unittest

from repo_ready.harness_eval_paired_harness_comparator import (
    bootstrap_delta,
    compare_harnesses,
    exact_binomial_two_sided,
    mcnemar_test,
)


def _tasks(a_only: int, b_only: int, both: int, neither: int):
    a: dict[str, bool] = {}
    b: dict[str, bool] = {}
    i = 0
    for count, (pa, pb) in (
        (a_only, (True, False)),
        (b_only, (False, True)),
        (both, (True, True)),
        (neither, (False, False)),
    ):
        for _ in range(count):
            key = f"public-repo-{i:03d}"
            a[key], b[key] = pa, pb
            i += 1
    return a, b


class TestExactBinomial(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(exact_binomial_two_sided(0, 0), 1.0)
        self.assertEqual(exact_binomial_two_sided(5, 10), 1.0)
        self.assertAlmostEqual(exact_binomial_two_sided(0, 10), 2 / 1024)
        self.assertAlmostEqual(exact_binomial_two_sided(10, 10), 2 / 1024)
        self.assertAlmostEqual(exact_binomial_two_sided(1, 5), 12 / 32)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            exact_binomial_two_sided(3, 2)
        with self.assertRaises(ValueError):
            exact_binomial_two_sided(-1, 2)
        with self.assertRaises(TypeError):
            exact_binomial_two_sided(True, 2)


class TestMcNemar(unittest.TestCase):
    def test_counts_and_statistic(self) -> None:
        a, b = _tasks(2, 8, 5, 3)
        pairs = [(a[k], b[k]) for k in sorted(a)]
        r = mcnemar_test(pairs)
        self.assertEqual((r.a_only, r.b_only, r.both_pass, r.both_fail), (2, 8, 5, 3))
        self.assertAlmostEqual(r.statistic, (6 - 1) ** 2 / 10)
        self.assertAlmostEqual(r.p_value_exact, 2 * (1 + 10 + 45) / 1024)

    def test_no_discordant(self) -> None:
        r = mcnemar_test([(True, True), (False, False)])
        self.assertEqual(r.statistic, 0.0)
        self.assertEqual(r.p_value_exact, 1.0)

    def test_empty(self) -> None:
        with self.assertRaises(ValueError):
            mcnemar_test([])


class TestBootstrap(unittest.TestCase):
    def test_deterministic(self) -> None:
        pairs = [(False, True)] * 6 + [(True, True)] * 4
        one = bootstrap_delta(pairs, n_resamples=200, seed=7)
        two = bootstrap_delta(pairs, n_resamples=200, seed=7)
        self.assertEqual(one, two)
        self.assertAlmostEqual(one.observed_delta, 0.6)

    def test_constant_difference_has_point_interval(self) -> None:
        r = bootstrap_delta([(False, True)] * 5, n_resamples=50)
        self.assertEqual((r.ci_low, r.ci_high), (1.0, 1.0))

    def test_interval_ordered_and_bounded(self) -> None:
        pairs = [(True, False), (False, True), (True, True), (False, False)] * 3
        r = bootstrap_delta(pairs, n_resamples=300, seed=3)
        self.assertLessEqual(r.ci_low, r.ci_high)
        self.assertGreaterEqual(r.ci_low, -1.0)
        self.assertLessEqual(r.ci_high, 1.0)

    def test_invalid(self) -> None:
        pairs = [(True, False)]
        with self.assertRaises(ValueError):
            bootstrap_delta([])
        with self.assertRaises(ValueError):
            bootstrap_delta(pairs, n_resamples=0)
        with self.assertRaises(TypeError):
            bootstrap_delta(pairs, n_resamples=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bootstrap_delta(pairs, confidence=1.0)
        with self.assertRaises(ValueError):
            bootstrap_delta(pairs, confidence=math.nan)
        with self.assertRaises(TypeError):
            bootstrap_delta(pairs, confidence="0.9")  # type: ignore[arg-type]


class TestCompare(unittest.TestCase):
    def test_clear_b_win(self) -> None:
        a, b = _tasks(0, 12, 10, 8)
        r = compare_harnesses(a, b, n_resamples=500, seed=1)
        self.assertTrue(r.significant)
        self.assertEqual(r.winner, "B")
        self.assertEqual(r.n_tasks, 30)
        self.assertAlmostEqual(r.rate_a, 10 / 30)
        self.assertAlmostEqual(r.rate_b, 22 / 30)

    def test_clear_a_win(self) -> None:
        a, b = _tasks(12, 0, 10, 8)
        self.assertEqual(compare_harnesses(a, b, n_resamples=500).winner, "A")

    def test_tie(self) -> None:
        a, b = _tasks(3, 3, 10, 4)
        r = compare_harnesses(a, b, n_resamples=500)
        self.assertFalse(r.significant)
        self.assertEqual(r.winner, "tie")

    def test_identical(self) -> None:
        a, _ = _tasks(0, 0, 5, 5)
        r = compare_harnesses(a, dict(a), n_resamples=20)
        self.assertEqual(r.winner, "tie")
        self.assertEqual(r.bootstrap.observed_delta, 0.0)

    def test_to_dict_is_json_stable(self) -> None:
        a, b = _tasks(1, 6, 4, 4)
        first = compare_harnesses(a, b, n_resamples=100, seed=5).to_dict()
        second = compare_harnesses(a, b, n_resamples=100, seed=5).to_dict()
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )

    def test_unpaired_tasks_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_harnesses({"t1": True}, {"t2": True})

    def test_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_harnesses({}, {})

    def test_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            compare_harnesses([("t", True)], {"t": True})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compare_harnesses({"t": 1}, {"t": True})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            compare_harnesses({"": True}, {"": True})

    def test_bad_alpha(self) -> None:
        with self.assertRaises(ValueError):
            compare_harnesses({"t": True}, {"t": False}, alpha=0.0)
        with self.assertRaises(ValueError):
            compare_harnesses({"t": True}, {"t": False}, alpha=1.5)


if __name__ == "__main__":
    unittest.main()
