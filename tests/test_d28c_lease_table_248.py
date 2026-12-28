import unittest

from repo_ready.d28c_lease_table_248 import (
    MAX_TTL,
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


def record(**overrides):
    base = {"resource": "jobs/a", "holder": "w1", "token": 3, "granted_at": 10, "expires_at": 40}
    base.update(overrides)
    return base


class TestGrant(unittest.TestCase):
    def test_grant_issues_increasing_tokens(self) -> None:
        table = LeaseTable()
        first = table.grant("jobs/a", "w1", now=0, ttl=30)
        second = table.grant("jobs/b", "w2", now=5, ttl=10)
        self.assertEqual(first, Lease("jobs/a", "w1", 1, 0, 30))
        self.assertEqual(second, Lease("jobs/b", "w2", 2, 5, 15))

    def test_live_lease_conflicts_even_for_same_holder(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=0, ttl=30)
        for holder in ("w1", "w2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                table.grant("jobs/a", holder, now=29, ttl=30)

    def test_expired_lease_can_be_regranted_at_exact_expiry(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=0, ttl=30)
        lease = table.grant("jobs/a", "w2", now=30, ttl=1)
        self.assertEqual(lease, Lease("jobs/a", "w2", 2, 30, 31))

    def test_ttl_boundaries(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.grant("a", "w", now=0, ttl=1).expires_at, 1)
        self.assertEqual(table.grant("b", "w", now=0, ttl=MAX_TTL).expires_at, MAX_TTL)
        for ttl in (0, -1, MAX_TTL + 1, 1.5, True, "5", None):
            with self.subTest(ttl=ttl), self.assertRaises(LeaseError):
                table.grant("c", "w", now=0, ttl=ttl)

    def test_rejects_bad_names(self) -> None:
        table = LeaseTable()
        for name in ("", " a", "a ", "a\nb", 7, None, b"a"):
            with self.subTest(name=name):
                with self.assertRaises(LeaseError):
                    table.grant(name, "w", now=0, ttl=5)
                with self.assertRaises(LeaseError):
                    table.grant("a", name, now=0, ttl=5)
        self.assertEqual(table.to_records(), [])

    def test_rejects_bad_and_backwards_clock(self) -> None:
        table = LeaseTable()
        for now in (-1, 1.0, False, "0", None):
            with self.subTest(now=now), self.assertRaises(LeaseError):
                table.grant("a", "w", now=now, ttl=5)
        table.grant("a", "w", now=10, ttl=5)
        with self.assertRaises(LeaseError):
            table.grant("b", "w", now=9, ttl=5)
        self.assertEqual(table.grant("b", "w", now=10, ttl=5).token, 2)


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("jobs/a", "w1", now=0, ttl=10)

    def test_renew_keeps_token_and_extends_expiry(self) -> None:
        renewed = self.table.renew("jobs/a", "w1", self.lease.token, now=9, ttl=20)
        self.assertEqual(renewed, Lease("jobs/a", "w1", 1, 9, 29))
        self.assertEqual(self.table.active(now=28), (renewed,))

    def test_renew_rejects_wrong_holder_token_or_expired(self) -> None:
        cases = [
            ("w2", 1, 5),
            ("w1", 2, 5),
            ("w1", 1, 10),
        ]
        for holder, token, now in cases:
            with self.subTest(holder=holder, token=token, now=now), self.assertRaises(StaleTokenError):
                self.table.renew("jobs/a", holder, token, now=now, ttl=5)

    def test_renew_unknown_resource(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("jobs/missing", "w1", 1, now=0, ttl=5)

    def test_renew_rejects_bad_token(self) -> None:
        for token in (0, -1, True, "1", None):
            with self.subTest(token=token), self.assertRaises(LeaseError):
                self.table.renew("jobs/a", "w1", token, now=1, ttl=5)

    def test_release_frees_resource(self) -> None:
        self.assertEqual(self.table.release("jobs/a", "w1", 1, now=3), self.lease)
        self.assertEqual(self.table.active(now=3), ())
        self.assertEqual(self.table.grant("jobs/a", "w2", now=3, ttl=5).token, 2)

    def test_release_requires_live_matching_lease(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("jobs/a", "w2", 1, now=3)
        with self.assertRaises(StaleTokenError):
            self.table.release("jobs/a", "w1", 1, now=10)
        self.assertEqual(len(self.table.to_records()), 1)


class TestFencing(unittest.TestCase):
    def test_old_token_is_fenced_after_regrant(self) -> None:
        table = LeaseTable()
        old = table.grant("jobs/a", "w1", now=0, ttl=10)
        self.assertEqual(table.check_fence("jobs/a", old.token, now=9), old)
        new = table.grant("jobs/a", "w2", now=10, ttl=10)
        with self.assertRaises(StaleTokenError):
            table.check_fence("jobs/a", old.token, now=11)
        self.assertEqual(table.check_fence("jobs/a", new.token, now=11), new)

    def test_expired_and_unknown_are_stale(self) -> None:
        table = LeaseTable()
        lease = table.grant("jobs/a", "w1", now=0, ttl=10)
        with self.assertRaises(StaleTokenError):
            table.check_fence("jobs/other", lease.token, now=1)
        with self.assertRaises(StaleTokenError):
            table.check_fence("jobs/a", lease.token, now=10)

    def test_rejects_bad_token(self) -> None:
        table = LeaseTable()
        for token in (0, False, 1.0):
            with self.subTest(token=token), self.assertRaises(LeaseError):
                table.check_fence("jobs/a", token, now=0)


class TestSweepAndActive(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(now=0), ())
        self.assertEqual(table.active(now=0), ())
        self.assertEqual(table.to_records(), [])

    def test_sweep_orders_by_expiry_then_resource(self) -> None:
        table = LeaseTable()
        table.grant("c", "w", now=0, ttl=5)
        table.grant("a", "w", now=0, ttl=5)
        table.grant("b", "w", now=0, ttl=3)
        table.grant("d", "w", now=0, ttl=6)
        expired = table.sweep(now=5)
        self.assertEqual([lease.resource for lease in expired], ["b", "a", "c"])
        self.assertEqual([lease.resource for lease in table.active(now=5)], ["d"])
        self.assertEqual(table.sweep(now=5), ())

    def test_active_is_sorted_and_does_not_remove(self) -> None:
        table = LeaseTable()
        table.grant("z", "w", now=0, ttl=10)
        table.grant("m", "w", now=0, ttl=2)
        table.grant("a", "w", now=0, ttl=10)
        self.assertEqual([lease.resource for lease in table.active(now=2)], ["a", "z"])
        self.assertEqual([row["resource"] for row in table.to_records()], ["a", "m", "z"])


class TestRecords(unittest.TestCase):
    def test_round_trip_is_deterministic(self) -> None:
        table = LeaseTable()
        table.grant("b", "w2", now=0, ttl=5)
        table.grant("a", "w1", now=1, ttl=5)
        records = table.to_records()
        self.assertEqual(
            records,
            [
                {"resource": "a", "holder": "w1", "token": 2, "granted_at": 1, "expires_at": 6},
                {"resource": "b", "holder": "w2", "token": 1, "granted_at": 0, "expires_at": 5},
            ],
        )
        restored = LeaseTable.from_records(reversed(records))
        self.assertEqual(restored.to_records(), records)

    def test_restored_table_continues_tokens_and_clock(self) -> None:
        table = LeaseTable.from_records([record()])
        with self.assertRaises(LeaseError):
            table.grant("jobs/b", "w2", now=9, ttl=5)
        self.assertEqual(table.grant("jobs/b", "w2", now=10, ttl=5).token, 4)
        self.assertEqual(table.check_fence("jobs/a", 3, now=39).holder, "w1")

    def test_empty_records(self) -> None:
        self.assertEqual(LeaseTable.from_records([]).to_records(), [])

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [record(token=0)],
            [record(token=True)],
            [record(holder="")],
            [record(resource=None)],
            [record(granted_at=-1)],
            [record(expires_at=10)],
            [record(expires_at=10 + MAX_TTL + 1)],
            [record(extra=1)],
            [{key: value for key, value in record().items() if key != "holder"}],
            [record(), record(token=4)],
            [record(), record(resource="jobs/b")],
            ["not a mapping"],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)

    def test_rejects_non_iterable_records(self) -> None:
        for records in (None, 5, "abc", record()):
            with self.subTest(records=records), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)

    def test_accepts_ttl_boundary_record(self) -> None:
        table = LeaseTable.from_records([record(granted_at=0, expires_at=MAX_TTL)])
        self.assertEqual(table.to_records()[0]["expires_at"], MAX_TTL)


if __name__ == "__main__":
    unittest.main()
