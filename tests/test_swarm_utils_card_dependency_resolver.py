import itertools
import unittest

from repo_ready.swarm_utils_card_dependency_resolver import (
    Card,
    CardDependencyError,
    Frontier,
    resolve_frontier,
    runnable_cards,
)


def _pipeline() -> list[Card]:
    """A Graded job flow: scan the public repo, then patch the private repo."""
    return [
        Card("scan-public-repo"),
        Card("scan-private-repo"),
        Card("plan-fix", ("scan-public-repo", "scan-private-repo")),
        Card("patch-private-repo", ("plan-fix",)),
        Card("write-tests", ("plan-fix",)),
        Card("graded-review", ("patch-private-repo", "write-tests")),
    ]


class TestCard(unittest.TestCase):
    def test_dependencies_are_sorted_and_deduplicated(self) -> None:
        card = Card("graded-review", ("b", "a", "b"))
        self.assertEqual(card.depends_on, ("a", "b"))

    def test_accepts_any_iterable_of_dependencies(self) -> None:
        self.assertEqual(Card("x", ["b", "a"]).depends_on, ("a", "b"))

    def test_rejects_invalid_ids(self) -> None:
        for bad in ("", "   ", None, 7):
            with self.subTest(bad=bad), self.assertRaises(CardDependencyError):
                Card(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_dependencies(self) -> None:
        for bad in ("abc", 5, ("ok", ""), ("ok", None)):
            with self.subTest(bad=bad), self.assertRaises(CardDependencyError):
                Card("x", bad)  # type: ignore[arg-type]

    def test_rejects_self_dependency(self) -> None:
        with self.assertRaisesRegex(CardDependencyError, "depends on itself"):
            Card("x", ("x",))


class TestResolveFrontier(unittest.TestCase):
    def test_roots_are_runnable_when_nothing_has_started(self) -> None:
        frontier = resolve_frontier(_pipeline())
        self.assertEqual(frontier.runnable, ("scan-private-repo", "scan-public-repo"))
        self.assertEqual(
            frontier.waiting,
            ("graded-review", "patch-private-repo", "plan-fix", "write-tests"),
        )
        self.assertEqual(frontier.stalled, ())
        self.assertFalse(frontier.is_done)

    def test_card_runnable_only_when_all_dependencies_completed(self) -> None:
        frontier = resolve_frontier(_pipeline(), completed=["scan-public-repo"])
        self.assertEqual(frontier.runnable, ("scan-private-repo",))
        self.assertIn("plan-fix", frontier.waiting)

        frontier = resolve_frontier(
            _pipeline(), completed=["scan-public-repo", "scan-private-repo"]
        )
        self.assertEqual(frontier.runnable, ("plan-fix",))

    def test_in_flight_cards_are_not_runnable_and_hold_dependents(self) -> None:
        frontier = resolve_frontier(
            _pipeline(),
            completed=["scan-public-repo", "scan-private-repo", "plan-fix"],
            in_flight=["write-tests"],
        )
        self.assertEqual(frontier.runnable, ("patch-private-repo",))
        self.assertEqual(frontier.in_flight, ("write-tests",))
        self.assertEqual(frontier.waiting, ("graded-review",))

    def test_blocked_cards_stall_transitive_dependents(self) -> None:
        frontier = resolve_frontier(
            _pipeline(),
            completed=["scan-public-repo"],
            blocked=["scan-private-repo"],
        )
        self.assertEqual(frontier.runnable, ())
        self.assertEqual(frontier.blocked, ("scan-private-repo",))
        self.assertEqual(
            frontier.stalled,
            ("graded-review", "patch-private-repo", "plan-fix", "write-tests"),
        )
        self.assertEqual(frontier.waiting, ())

    def test_blocked_branch_does_not_stall_independent_branch(self) -> None:
        frontier = resolve_frontier(
            _pipeline(),
            completed=["scan-public-repo", "scan-private-repo", "plan-fix"],
            blocked=["patch-private-repo"],
        )
        self.assertEqual(frontier.runnable, ("write-tests",))
        self.assertEqual(frontier.stalled, ("graded-review",))

    def test_all_completed_is_done(self) -> None:
        ids = [card.card_id for card in _pipeline()]
        frontier = resolve_frontier(_pipeline(), completed=ids)
        self.assertTrue(frontier.is_done)
        self.assertEqual(frontier.completed, tuple(sorted(ids)))
        self.assertEqual(frontier.runnable, ())

    def test_empty_input(self) -> None:
        self.assertEqual(
            resolve_frontier([]), Frontier((), (), (), (), (), ())
        )
        self.assertTrue(resolve_frontier([]).is_done)

    def test_result_is_independent_of_input_order(self) -> None:
        cards = _pipeline()
        expected = resolve_frontier(
            cards, completed=["scan-public-repo"], blocked=["write-tests"]
        )
        for perm in itertools.permutations(cards):
            with self.subTest(order=[card.card_id for card in perm]):
                self.assertEqual(
                    resolve_frontier(
                        perm, completed={"scan-public-repo"}, blocked=("write-tests",)
                    ),
                    expected,
                )

    def test_runnable_cards_shortcut(self) -> None:
        self.assertEqual(
            runnable_cards(_pipeline(), completed=["scan-public-repo"]),
            ("scan-private-repo",),
        )

    def test_long_chain_does_not_hit_recursion_limit(self) -> None:
        cards = [Card("c00000")] + [
            Card(f"c{i:05d}", (f"c{i - 1:05d}",)) for i in range(1, 5000)
        ]
        frontier = resolve_frontier(cards, blocked=["c00000"])
        self.assertEqual(len(frontier.stalled), 4999)
        self.assertEqual(runnable_cards(cards), ("c00000",))


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_card_items(self) -> None:
        with self.assertRaisesRegex(CardDependencyError, "expected a Card"):
            resolve_frontier(["scan-public-repo"])  # type: ignore[list-item]

    def test_rejects_duplicate_card_ids(self) -> None:
        with self.assertRaisesRegex(CardDependencyError, "duplicate"):
            resolve_frontier([Card("a"), Card("a")])

    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(CardDependencyError, "unknown card 'missing'"):
            resolve_frontier([Card("a", ("missing",))])

    def test_rejects_cycles(self) -> None:
        cards = [Card("a", ("c",)), Card("b", ("a",)), Card("c", ("b",)), Card("d")]
        with self.assertRaisesRegex(CardDependencyError, "cycle among cards: a, b, c$"):
            resolve_frontier(cards)

    def test_rejects_unknown_ids_in_states(self) -> None:
        for state in ("completed", "in_flight", "blocked"):
            with self.subTest(state=state), self.assertRaisesRegex(
                CardDependencyError, f"{state} names unknown card"
            ):
                resolve_frontier(_pipeline(), **{state: ["nope"]})

    def test_rejects_card_in_multiple_states(self) -> None:
        with self.assertRaisesRegex(CardDependencyError, "both completed and blocked"):
            resolve_frontier(
                _pipeline(),
                completed=["scan-public-repo"],
                blocked=["scan-public-repo"],
            )

    def test_rejects_started_card_with_incomplete_dependencies(self) -> None:
        for state in ("completed", "in_flight"):
            with self.subTest(state=state), self.assertRaisesRegex(
                CardDependencyError, "incomplete dependencies"
            ):
                resolve_frontier(_pipeline(), **{state: ["plan-fix"]})

    def test_rejects_malformed_state_collections(self) -> None:
        for bad in ("scan-public-repo", 3, [""], [None]):
            with self.subTest(bad=bad), self.assertRaises(CardDependencyError):
                resolve_frontier(_pipeline(), completed=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
