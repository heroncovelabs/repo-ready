import dataclasses
import math
import unittest

from repo_ready.pg_ddl_read_replica_lag_guard import (
    PRIMARY_REQUIRED,
    REPLICA_SAFE,
    ReadQuery,
    ReadRoute,
    ReplicaLag,
    ReplicaLagGuardError,
    classify_read,
    classify_reads,
)


class TestReadQuery(unittest.TestCase):
    def test_normalizes_name_budget_and_tables(self) -> None:
        query = ReadQuery("  report  ", 5, tables=["Orders", "orders", "users"])
        self.assertEqual(query.name, "report")
        self.assertEqual(query.freshness_budget_s, 5.0)
        self.assertIsInstance(query.freshness_budget_s, float)
        self.assertEqual(query.tables, frozenset({"orders", "users"}))

    def test_infinite_budget_allowed(self) -> None:
        self.assertEqual(ReadQuery("archive", math.inf).freshness_budget_s, math.inf)

    def test_rejects_invalid_values(self) -> None:
        bad_kwargs = [
            {"name": "", "freshness_budget_s": 1},
            {"name": "   ", "freshness_budget_s": 1},
            {"name": 3, "freshness_budget_s": 1},
            {"name": "q", "freshness_budget_s": -0.5},
            {"name": "q", "freshness_budget_s": math.nan},
            {"name": "q", "freshness_budget_s": True},
            {"name": "q", "freshness_budget_s": "5"},
            {"name": "q", "freshness_budget_s": None},
            {"name": "q", "freshness_budget_s": 1, "tables": "orders"},
            {"name": "q", "freshness_budget_s": 1, "tables": 7},
            {"name": "q", "freshness_budget_s": 1, "tables": ["orders", ""]},
            {"name": "q", "freshness_budget_s": 1, "read_your_writes": 1},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ReplicaLagGuardError):
                ReadQuery(**kwargs)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ReadQuery("q", 1).name = "other"  # type: ignore[misc]


class TestReplicaLag(unittest.TestCase):
    def test_accepts_known_and_unknown_lag(self) -> None:
        self.assertEqual(ReplicaLag(" r1 ", 2).lag_s, 2.0)
        self.assertEqual(ReplicaLag(" r1 ", 2).replica, "r1")
        self.assertIsNone(ReplicaLag("r2", None).lag_s)
        self.assertEqual(ReplicaLag("r3", 0).lag_s, 0.0)

    def test_rejects_invalid_values(self) -> None:
        for replica, lag in [
            ("", 1),
            (None, 1),
            ("r", -1),
            ("r", math.nan),
            ("r", math.inf),
            ("r", False),
            ("r", "1"),
        ]:
            with self.subTest(replica=replica, lag=lag), self.assertRaises(ReplicaLagGuardError):
                ReplicaLag(replica, lag)  # type: ignore[arg-type]


class TestClassifyReads(unittest.TestCase):
    def setUp(self) -> None:
        self.lags = [ReplicaLag("replica-b", 3.0), ReplicaLag("replica-a", 1.5)]

    def test_replica_safe_picks_least_lagged_replica(self) -> None:
        route = classify_read(ReadQuery("dashboard", 2.0), self.lags)
        self.assertEqual(
            route,
            ReadRoute("dashboard", REPLICA_SAFE, "replica-a", "lag 1.5s within budget 2s"),
        )
        self.assertTrue(route.replica_safe)

    def test_lag_equal_to_budget_is_replica_safe(self) -> None:
        route = classify_read(ReadQuery("q", 1.5), self.lags)
        self.assertEqual(route.decision, REPLICA_SAFE)

    def test_lag_over_budget_requires_primary(self) -> None:
        route = classify_read(ReadQuery("checkout", 1.0), self.lags)
        self.assertEqual(
            route,
            ReadRoute(
                "checkout",
                PRIMARY_REQUIRED,
                None,
                "lowest known lag 1.5s exceeds budget 1s",
            ),
        )
        self.assertFalse(route.replica_safe)

    def test_zero_budget_needs_zero_lag(self) -> None:
        self.assertEqual(classify_read(ReadQuery("q", 0), self.lags).decision, PRIMARY_REQUIRED)
        caught_up = [ReplicaLag("r", 0)]
        self.assertEqual(classify_read(ReadQuery("q", 0), caught_up).decision, REPLICA_SAFE)

    def test_tie_broken_by_replica_name(self) -> None:
        lags = [ReplicaLag("z", 1), ReplicaLag("m", 1), ReplicaLag("x", 4)]
        self.assertEqual(classify_read(ReadQuery("q", 2), lags).replica, "m")

    def test_unknown_lag_replicas_are_skipped(self) -> None:
        lags = [ReplicaLag("blind", None), ReplicaLag("known", 4)]
        self.assertEqual(classify_read(ReadQuery("q", 5), lags).replica, "known")

    def test_all_unknown_lag_requires_primary(self) -> None:
        route = classify_read(ReadQuery("q", math.inf), [ReplicaLag("blind", None)])
        self.assertEqual(route.decision, PRIMARY_REQUIRED)
        self.assertEqual(route.reason, "replication lag unknown on every replica")

    def test_no_replicas_requires_primary(self) -> None:
        route = classify_read(ReadQuery("q", math.inf), [])
        self.assertEqual(route, ReadRoute("q", PRIMARY_REQUIRED, None, "no replicas configured"))

    def test_infinite_budget_accepts_any_known_lag(self) -> None:
        route = classify_read(ReadQuery("archive", math.inf), [ReplicaLag("r", 9000)])
        self.assertEqual(route.reason, "lag 9000s within budget unbounded")
        self.assertEqual(route.decision, REPLICA_SAFE)

    def test_read_your_writes_requires_primary(self) -> None:
        route = classify_read(ReadQuery("profile", math.inf, read_your_writes=True), self.lags)
        self.assertEqual(route.decision, PRIMARY_REQUIRED)
        self.assertEqual(route.reason, "query requires read-your-writes consistency")

    def test_ddl_in_flight_requires_primary(self) -> None:
        query = ReadQuery("orders", math.inf, tables=["orders", "users", "items"])
        route = classify_read(query, self.lags, ddl_tables=["Users", "Items", "audit"])
        self.assertEqual(route.decision, PRIMARY_REQUIRED)
        self.assertEqual(route.reason, "DDL in flight on: items, users")

    def test_ddl_on_unrelated_table_does_not_block(self) -> None:
        query = ReadQuery("orders", 5, tables=["orders"])
        route = classify_read(query, self.lags, ddl_tables=["users"])
        self.assertEqual(route.decision, REPLICA_SAFE)

    def test_results_sorted_by_query_name_and_deterministic(self) -> None:
        queries = [ReadQuery("c", 0.5), ReadQuery("a", 10), ReadQuery("b", 2)]
        first = classify_reads(queries, self.lags)
        second = classify_reads(list(reversed(queries)), list(reversed(self.lags)))
        self.assertEqual(first, second)
        self.assertEqual([route.query for route in first], ["a", "b", "c"])
        self.assertEqual(
            [route.decision for route in first],
            [REPLICA_SAFE, REPLICA_SAFE, PRIMARY_REQUIRED],
        )

    def test_accepts_generators(self) -> None:
        routes = classify_reads(
            (ReadQuery(name, 2) for name in ("x", "y")),
            (lag for lag in self.lags),
            (table for table in ("t",)),
        )
        self.assertEqual(len(routes), 2)

    def test_empty_queries_yield_empty_result(self) -> None:
        self.assertEqual(classify_reads([], self.lags), ())

    def test_rejects_duplicates(self) -> None:
        with self.assertRaisesRegex(ReplicaLagGuardError, "duplicate query 'q'"):
            classify_reads([ReadQuery("q", 1), ReadQuery(" q ", 2)], self.lags)
        with self.assertRaisesRegex(ReplicaLagGuardError, "duplicate replica 'r'"):
            classify_reads([ReadQuery("q", 1)], [ReplicaLag("r", 1), ReplicaLag("r", None)])

    def test_rejects_wrong_item_types(self) -> None:
        with self.assertRaises(ReplicaLagGuardError):
            classify_reads(["q"], self.lags)  # type: ignore[list-item]
        with self.assertRaises(ReplicaLagGuardError):
            classify_reads([ReadQuery("q", 1)], [("r", 1)])  # type: ignore[list-item]

    def test_rejects_non_iterable_collections(self) -> None:
        query = ReadQuery("q", 1)
        with self.assertRaises(ReplicaLagGuardError):
            classify_reads(query, self.lags)  # type: ignore[arg-type]
        with self.assertRaises(ReplicaLagGuardError):
            classify_reads([query], "replica-a")  # type: ignore[arg-type]
        with self.assertRaises(ReplicaLagGuardError):
            classify_reads([query], self.lags, ddl_tables="orders")
        with self.assertRaises(ReplicaLagGuardError):
            classify_reads([query], self.lags, ddl_tables=[""])


if __name__ == "__main__":
    unittest.main()
