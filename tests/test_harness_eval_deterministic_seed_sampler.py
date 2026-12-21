import hashlib
import unittest

from repo_ready.harness_eval_deterministic_seed_sampler import (
    SamplerError,
    Task,
    proportional_quotas,
    proportional_sample,
    sort_key,
    stratified_sample,
)


def _tasks() -> list[Task]:
    out = []
    for i in range(6):
        out.append(Task(f"pub-{i}", "alpha", "public repo"))
    for i in range(4):
        out.append(Task(f"priv-{i}", "beta", "private repo"))
    for i in range(2):
        out.append(Task(f"gr-{i}", "gamma"))
    return out


class TestSortKey(unittest.TestCase):
    def test_known_digest_is_stable(self) -> None:
        expected = hashlib.sha256(b"7\x1fs\x1ft").hexdigest()
        self.assertEqual(sort_key(7, "s", "t"), expected)

    def test_int_and_str_seed_match(self) -> None:
        self.assertEqual(sort_key(3, "a", "b"), sort_key("3", "a", "b"))

    def test_separator_prevents_collisions(self) -> None:
        self.assertNotEqual(sort_key("s", "ab", "c"), sort_key("s", "a", "bc"))

    def test_invalid_inputs(self) -> None:
        for args in ((1.5, "a", "b"), (True, "a", "b"), (1, "", "b"), (1, "a", "")):
            with self.assertRaises(SamplerError):
                sort_key(*args)  # type: ignore[arg-type]


class TestStratifiedSample(unittest.TestCase):
    def test_deterministic_and_order_independent(self) -> None:
        a = stratified_sample(_tasks(), 2, "seed")
        b = stratified_sample(list(reversed(_tasks())), 2, "seed")
        self.assertEqual(a, b)
        self.assertEqual(a, stratified_sample(_tasks(), 2, "seed"))

    def test_counts_and_grouping(self) -> None:
        got = stratified_sample(_tasks(), 2, 1)
        self.assertEqual([t.stratum for t in got], ["alpha"] * 2 + ["beta"] * 2 + ["gamma"] * 2)

    def test_seed_changes_selection(self) -> None:
        picks = {tuple(t.task_id for t in stratified_sample(_tasks(), {"alpha": 3}, s)) for s in range(8)}
        self.assertGreater(len(picks), 1)

    def test_strata_are_independent(self) -> None:
        full = stratified_sample(_tasks(), {"alpha": 3}, "k")
        more = stratified_sample(_tasks(), {"alpha": 3, "beta": 1}, "k")
        self.assertEqual(full, more[:3])

    def test_prefix_property(self) -> None:
        small = stratified_sample(_tasks(), {"alpha": 2}, "k")
        large = stratified_sample(_tasks(), {"alpha": 4}, "k")
        self.assertEqual(small, large[:2])

    def test_zero_and_full(self) -> None:
        self.assertEqual(stratified_sample(_tasks(), 0, "k"), ())
        self.assertEqual(len(stratified_sample(_tasks(), {"alpha": 6}, "k")), 6)

    def test_errors(self) -> None:
        with self.assertRaises(SamplerError):
            stratified_sample(_tasks(), 3, "k")
        with self.assertRaises(SamplerError):
            stratified_sample(_tasks(), {"nope": 1}, "k")
        with self.assertRaises(SamplerError):
            stratified_sample(_tasks(), -1, "k")
        with self.assertRaises(SamplerError):
            stratified_sample(_tasks(), True, "k")
        with self.assertRaises(SamplerError):
            stratified_sample(_tasks(), 1, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(SamplerError):
            stratified_sample([Task("x", "s"), Task("x", "s")], 1, "k")
        with self.assertRaises(SamplerError):
            stratified_sample([Task("x", "s", "other")], 1, "k")
        with self.assertRaises(SamplerError):
            stratified_sample(["x"], 1, "k")  # type: ignore[list-item]

    def test_same_id_in_different_strata_allowed(self) -> None:
        got = stratified_sample([Task("x", "a"), Task("x", "b")], 1, "k")
        self.assertEqual(len(got), 2)


class TestProportional(unittest.TestCase):
    def test_quotas_sum_and_ties(self) -> None:
        q = proportional_quotas({"a": 1, "b": 1, "c": 1}, 2)
        self.assertEqual(q, {"a": 1, "b": 1, "c": 0})
        q = proportional_quotas({"a": 6, "b": 4, "c": 2}, 6)
        self.assertEqual(q, {"a": 3, "b": 2, "c": 1})

    def test_quota_edges(self) -> None:
        self.assertEqual(proportional_quotas({}, 0), {})
        self.assertEqual(proportional_quotas({"a": 0}, 0), {"a": 0})
        with self.assertRaises(SamplerError):
            proportional_quotas({"a": 2}, 3)
        with self.assertRaises(SamplerError):
            proportional_quotas({"a": -1}, 0)

    def test_proportional_sample(self) -> None:
        got = proportional_sample(_tasks(), 6, "k")
        self.assertEqual(len(got), 6)
        self.assertEqual(got, proportional_sample(list(reversed(_tasks())), 6, "k"))
        self.assertEqual({t.stratum for t in got}, {"alpha", "beta", "gamma"})


if __name__ == "__main__":
    unittest.main()
