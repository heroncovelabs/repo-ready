import unittest

from repo_ready.bt_subnet_gamma_credit_ledger import (
    ONE_TIME,
    PRIVATE_REPO,
    PUBLIC_REPO,
    RECURRING,
    GammaCreditLedger,
    LedgerError,
    RepoBalance,
    render_snapshot,
)


def _funded_ledger() -> GammaCreditLedger:
    ledger = GammaCreditLedger()
    ledger.mint_one_time("seed", 100, 0)
    ledger.mint_recurring("monthly", 50, 1, 2, 3)
    return ledger


class TestMints(unittest.TestCase):
    def test_one_time_mint_issues_once(self) -> None:
        ledger = GammaCreditLedger()
        mint = ledger.mint_one_time("seed", 100, 2)
        self.assertEqual(mint.kind, ONE_TIME)
        self.assertEqual(mint.issue_periods(), (2,))
        self.assertEqual(mint.total, 100)
        self.assertEqual(ledger.minted_through(1), 0)
        self.assertEqual(ledger.minted_through(2), 100)
        self.assertEqual(ledger.minted_through(99), 100)

    def test_recurring_mint_follows_schedule(self) -> None:
        ledger = GammaCreditLedger()
        mint = ledger.mint_recurring("monthly", 50, 1, 2, 3)
        self.assertEqual(mint.kind, RECURRING)
        self.assertEqual(mint.issue_periods(), (1, 3, 5))
        self.assertEqual(mint.total, 150)
        self.assertEqual(
            [ledger.minted_through(p) for p in range(7)],
            [0, 50, 50, 100, 100, 150, 150],
        )

    def test_mints_are_summed(self) -> None:
        ledger = _funded_ledger()
        self.assertEqual(ledger.minted_through(0), 100)
        self.assertEqual(ledger.minted_through(5), 250)
        self.assertEqual(len(ledger.mints), 2)

    def test_invalid_mint_inputs(self) -> None:
        ledger = GammaCreditLedger()
        cases = [
            lambda: ledger.mint_one_time("", 10, 0),
            lambda: ledger.mint_one_time("   ", 10, 0),
            lambda: ledger.mint_one_time(None, 10, 0),  # type: ignore[arg-type]
            lambda: ledger.mint_one_time("m", 0, 0),
            lambda: ledger.mint_one_time("m", -5, 0),
            lambda: ledger.mint_one_time("m", 1.5, 0),  # type: ignore[arg-type]
            lambda: ledger.mint_one_time("m", True, 0),  # type: ignore[arg-type]
            lambda: ledger.mint_one_time("m", 10, -1),
            lambda: ledger.mint_one_time("m", 10, "1"),  # type: ignore[arg-type]
            lambda: ledger.mint_recurring("r", 10, 0, 0, 3),
            lambda: ledger.mint_recurring("r", 10, 0, 1, 0),
            lambda: ledger.mint_recurring("r", 10, 0, False, 3),  # type: ignore[arg-type]
        ]
        for case in cases:
            with self.assertRaises(LedgerError):
                case()
        self.assertEqual(ledger.mints, ())

    def test_entry_ids_are_stripped_and_unique(self) -> None:
        ledger = GammaCreditLedger()
        mint = ledger.mint_one_time("  seed ", 10, 0)
        self.assertEqual(mint.entry_id, "seed")
        with self.assertRaisesRegex(LedgerError, "duplicate"):
            ledger.mint_recurring("seed", 10, 0, 1, 2)


class TestAllocations(unittest.TestCase):
    def test_allocation_reduces_unallocated(self) -> None:
        ledger = GammaCreditLedger()
        ledger.mint_one_time("seed", 100, 0)
        allocation = ledger.allocate("a1", "acme/site", PUBLIC_REPO, 80, 0)
        ledger.mint_recurring("monthly", 50, 1, 2, 3)
        self.assertEqual(allocation.visibility, PUBLIC_REPO)
        self.assertEqual(ledger.unallocated(0), 20)
        self.assertEqual(ledger.unallocated(1), 70)
        self.assertEqual(ledger.allocation_remaining("a1"), 80)

    def test_allocation_cannot_exceed_minted_credits(self) -> None:
        ledger = _funded_ledger()
        with self.assertRaisesRegex(LedgerError, "only 150 are unallocated"):
            ledger.allocate("a1", "acme/site", PUBLIC_REPO, 151, 1)
        ledger.allocate("a1", "acme/site", PUBLIC_REPO, 150, 1)
        self.assertEqual(ledger.unallocated(1), 0)
        with self.assertRaises(LedgerError):
            ledger.allocate("a2", "acme/core", PRIVATE_REPO, 1, 2)
        ledger.allocate("a2", "acme/core", PRIVATE_REPO, 50, 3)
        self.assertEqual(ledger.unallocated(5), 50)

    def test_invalid_allocation_inputs(self) -> None:
        ledger = _funded_ledger()
        cases = [
            lambda: ledger.allocate("a", "", PUBLIC_REPO, 10, 1),
            lambda: ledger.allocate("a", "acme/site", "internal", 10, 1),
            lambda: ledger.allocate("a", "acme/site", PUBLIC_REPO, 0, 1),
            lambda: ledger.allocate("seed", "acme/site", PUBLIC_REPO, 10, 1),
            lambda: ledger.allocate("a", "acme/site", PUBLIC_REPO, 10, 0),
        ]
        for case in cases:
            with self.assertRaises(LedgerError):
                case()
        self.assertEqual(ledger.allocations, ())

    def test_repo_visibility_is_fixed(self) -> None:
        ledger = _funded_ledger()
        ledger.allocate("a1", "acme/site", PUBLIC_REPO, 10, 1)
        with self.assertRaisesRegex(LedgerError, "already tracked as a public repo"):
            ledger.allocate("a2", "acme/site", PRIVATE_REPO, 10, 1)
        ledger.allocate("a2", "acme/site", PUBLIC_REPO, 10, 1)
        self.assertEqual(len(ledger.allocations), 2)


class TestConsumption(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = _funded_ledger()
        self.ledger.allocate("a1", "acme/site", PUBLIC_REPO, 60, 1)
        self.ledger.allocate("a2", "acme/core", PRIVATE_REPO, 40, 1)

    def test_consumption_draws_down_allocation(self) -> None:
        self.ledger.consume("c1", "a1", 25, 2)
        self.ledger.consume("c2", "a1", 35, 3)
        self.assertEqual(self.ledger.allocation_remaining("a1"), 0)
        self.assertEqual(self.ledger.allocation_remaining("a2"), 40)
        self.assertEqual(self.ledger.consumed_through(2), 25)
        self.assertEqual(self.ledger.consumed_through(3), 60)

    def test_consumption_cannot_exceed_allocation(self) -> None:
        self.ledger.consume("c1", "a2", 30, 2)
        with self.assertRaisesRegex(LedgerError, "only 10 remaining"):
            self.ledger.consume("c2", "a2", 11, 2)
        self.assertEqual(len(self.ledger.consumptions), 1)

    def test_invalid_consumption_inputs(self) -> None:
        cases = [
            lambda: self.ledger.consume("c", "missing", 5, 2),
            lambda: self.ledger.consume("c", "", 5, 2),
            lambda: self.ledger.consume("c", "a1", 0, 2),
            lambda: self.ledger.consume("c", "a1", 5, 0),
            lambda: self.ledger.consume("a1", "a1", 5, 2),
        ]
        for case in cases:
            with self.assertRaises(LedgerError):
                case()
        self.assertEqual(self.ledger.consumptions, ())
        with self.assertRaises(LedgerError):
            self.ledger.allocation_remaining("missing")

    def test_entries_must_not_go_back_in_time(self) -> None:
        self.ledger.consume("c1", "a1", 5, 4)
        with self.assertRaisesRegex(LedgerError, "earlier than the last"):
            self.ledger.mint_one_time("late", 10, 3)


class TestSnapshot(unittest.TestCase):
    def _ledger(self) -> GammaCreditLedger:
        ledger = _funded_ledger()
        ledger.allocate("a1", "acme/site", PUBLIC_REPO, 60, 1)
        ledger.allocate("a2", "acme/core", PRIVATE_REPO, 40, 1)
        ledger.consume("c1", "a1", 20, 2)
        ledger.allocate("a3", "acme/site", PUBLIC_REPO, 30, 3)
        ledger.consume("c2", "a2", 15, 3)
        return ledger

    def test_snapshot_totals_and_repos(self) -> None:
        snapshot = self._ledger().snapshot(3)
        self.assertEqual(snapshot.minted, 200)
        self.assertEqual(snapshot.allocated, 130)
        self.assertEqual(snapshot.consumed, 35)
        self.assertEqual(snapshot.unallocated, 70)
        self.assertEqual(snapshot.outstanding, 95)
        self.assertEqual(
            snapshot.repos,
            (
                RepoBalance("acme/core", PRIVATE_REPO, 40, 15),
                RepoBalance("acme/site", PUBLIC_REPO, 90, 20),
            ),
        )
        self.assertEqual(snapshot.repos[1].remaining, 70)

    def test_snapshot_respects_period(self) -> None:
        snapshot = self._ledger().snapshot(2)
        self.assertEqual(snapshot.minted, 150)
        self.assertEqual(snapshot.allocated, 100)
        self.assertEqual(snapshot.consumed, 20)
        self.assertEqual(GammaCreditLedger().snapshot(0).repos, ())
        with self.assertRaises(LedgerError):
            self._ledger().snapshot(-1)

    def test_snapshot_is_deterministic(self) -> None:
        self.assertEqual(self._ledger().snapshot(5), self._ledger().snapshot(5))

    def test_render_snapshot(self) -> None:
        text = render_snapshot(self._ledger().snapshot(3))
        self.assertEqual(
            text,
            "Subnet Gamma credit ledger as of period 3\n"
            "Minted: 200\n"
            "Allocated: 130\n"
            "Consumed (settled): 35\n"
            "Unallocated: 70\n"
            "Outstanding: 95\n"
            "\n"
            "- acme/core (private repo): allocated 40, consumed 15, remaining 25\n"
            "- acme/site (public repo): allocated 90, consumed 20, remaining 70\n"
            "\n"
            "-- The Ormas team\n",
        )

    def test_render_empty_snapshot(self) -> None:
        text = render_snapshot(GammaCreditLedger().snapshot(0))
        self.assertTrue(text.startswith("Subnet Gamma credit ledger as of period 0\n"))
        self.assertTrue(text.endswith("Outstanding: 0\n\n-- The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
