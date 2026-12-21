import unittest
from dataclasses import FrozenInstanceError
from datetime import date

from repo_ready.deprecation_usage_audit import (
    DeprecatedSymbolUsage,
    DeprecationUsageAudit,
    audit_deprecation_usage,
)

AS_OF = "2026-12-21"

CATALOG = [
    {"symbol": "old.fetch", "replacement": "new.fetch", "removal_date": "2027-01-20"},
    {"symbol": "old.parse", "replacement": "new.parse", "removal_date": "2027-06-30"},
    {"symbol": "old.render", "removal_date": "2026-12-01"},
    {"symbol": "old.log"},
]


def symbols(audit: DeprecationUsageAudit) -> list[str]:
    return [offender.symbol for offender in audit.offenders]


class TestAuditDeprecationUsage(unittest.TestCase):
    def test_groups_usages_per_symbol(self) -> None:
        usages = [
            {"symbol": "old.fetch", "path": "app/api.py", "line": 12},
            {"symbol": "old.fetch", "path": "app/jobs.py", "line": 3, "count": 2},
            {"symbol": "old.render", "path": "app/views.py", "line": 40},
        ]
        audit = audit_deprecation_usage(usages, CATALOG, as_of=AS_OF)
        self.assertEqual(audit.as_of, AS_OF)
        self.assertEqual(
            audit.offenders[0],
            DeprecatedSymbolUsage(
                symbol="old.fetch",
                replacement="new.fetch",
                removal_date="2027-01-20",
                days_remaining=30,
                call_count=3,
                locations=("app/api.py:12", "app/jobs.py:3"),
            ),
        )
        render = audit.offenders[1]
        self.assertEqual(render.call_count, 1)
        self.assertEqual(render.days_remaining, -20)
        self.assertIsNone(render.replacement)
        self.assertEqual(audit.total_calls, 4)
        self.assertEqual(audit.unused_symbols, ("old.log", "old.parse"))
        self.assertFalse(audit.clean)

    def test_ranks_by_call_count_first(self) -> None:
        usages = [
            {"symbol": "old.log", "count": 5},
            {"symbol": "old.render", "count": 2},
            {"symbol": "old.fetch"},
        ]
        audit = audit_deprecation_usage(usages, CATALOG, as_of=AS_OF)
        self.assertEqual(symbols(audit), ["old.log", "old.render", "old.fetch"])

    def test_ties_broken_by_remaining_days_with_undated_last(self) -> None:
        usages = [{"symbol": s} for s in ("old.log", "old.parse", "old.fetch", "old.render")]
        audit = audit_deprecation_usage(usages, CATALOG, as_of=AS_OF)
        self.assertEqual(
            symbols(audit), ["old.render", "old.fetch", "old.parse", "old.log"]
        )

    def test_ties_broken_by_replacement_availability_then_symbol(self) -> None:
        catalog = [
            {"symbol": "c.none", "removal_date": "2027-02-01"},
            {"symbol": "b.repl", "replacement": "b.new", "removal_date": "2027-02-01"},
            {"symbol": "a.none", "removal_date": "2027-02-01"},
        ]
        usages = [{"symbol": s} for s in ("c.none", "a.none", "b.repl")]
        audit = audit_deprecation_usage(usages, catalog, as_of=AS_OF)
        self.assertEqual(symbols(audit), ["b.repl", "a.none", "c.none"])

    def test_ranking_independent_of_input_order(self) -> None:
        usages = [
            {"symbol": "old.fetch", "path": "b.py", "line": 1},
            {"symbol": "old.parse", "path": "a.py", "line": 2},
            {"symbol": "old.fetch", "path": "a.py", "line": 9},
        ]
        forward = audit_deprecation_usage(usages, CATALOG, as_of=AS_OF)
        backward = audit_deprecation_usage(
            list(reversed(usages)), list(reversed(CATALOG)), as_of=AS_OF
        )
        self.assertEqual(forward, backward)

    def test_ignores_symbols_outside_catalog(self) -> None:
        usages = [{"symbol": "fresh.api", "count": 100}, {"symbol": "old.parse"}]
        audit = audit_deprecation_usage(usages, CATALOG, as_of=AS_OF)
        self.assertEqual(symbols(audit), ["old.parse"])
        self.assertEqual(audit.total_calls, 1)

    def test_empty_inputs(self) -> None:
        audit = audit_deprecation_usage([], [], as_of=AS_OF)
        self.assertEqual(audit.offenders, ())
        self.assertEqual(audit.unused_symbols, ())
        self.assertEqual(audit.total_calls, 0)
        self.assertTrue(audit.clean)

    def test_no_usages_reports_all_symbols_unused(self) -> None:
        audit = audit_deprecation_usage([], CATALOG, as_of=AS_OF)
        self.assertTrue(audit.clean)
        self.assertEqual(
            audit.unused_symbols, ("old.fetch", "old.log", "old.parse", "old.render")
        )

    def test_locations_deduplicated_and_optional(self) -> None:
        usages = [
            {"symbol": "old.fetch", "path": "x.py", "line": 4},
            {"symbol": "old.fetch", "path": "x.py", "line": 4},
            {"symbol": "old.fetch", "path": "y.py"},
            {"symbol": "old.fetch"},
        ]
        offender = audit_deprecation_usage(usages, CATALOG, as_of=AS_OF).offenders[0]
        self.assertEqual(offender.call_count, 4)
        self.assertEqual(offender.locations, ("x.py:4", "y.py"))

    def test_symbols_and_replacements_are_stripped(self) -> None:
        catalog = [{"symbol": " old.fetch ", "replacement": "  ", "removal": "2027-01-01"}]
        usages = [{"symbol": "old.fetch  "}]
        offender = audit_deprecation_usage(usages, catalog, as_of=AS_OF).offenders[0]
        self.assertEqual(offender.symbol, "old.fetch")
        self.assertIsNone(offender.replacement)
        self.assertFalse(offender.has_replacement)
        self.assertEqual(offender.removal_date, "2027-01-01")

    def test_overdue_boundary(self) -> None:
        catalog = [
            {"symbol": "today", "removal_date": AS_OF},
            {"symbol": "tomorrow", "removal_date": "2026-12-22"},
            {"symbol": "undated"},
        ]
        usages = [{"symbol": s} for s in ("today", "tomorrow", "undated")]
        audit = audit_deprecation_usage(usages, catalog, as_of=AS_OF)
        self.assertEqual(
            {o.symbol: o.overdue for o in audit.offenders},
            {"today": True, "tomorrow": False, "undated": False},
        )
        self.assertEqual([o.days_remaining for o in audit.offenders], [0, 1, None])

    def test_accepts_date_objects(self) -> None:
        catalog = [{"symbol": "old.fetch", "removal_date": date(2027, 1, 1)}]
        audit = audit_deprecation_usage(
            [{"symbol": "old.fetch"}], catalog, as_of=date(2026, 12, 21)
        )
        self.assertEqual(audit.as_of, AS_OF)
        self.assertEqual(audit.offenders[0].days_remaining, 11)

    def test_results_are_frozen(self) -> None:
        audit = audit_deprecation_usage([{"symbol": "old.log"}], CATALOG, as_of=AS_OF)
        with self.assertRaises(FrozenInstanceError):
            audit.offenders[0].call_count = 9  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            audit.as_of = "2000-01-01"  # type: ignore[misc]


class TestAuditDeprecationUsageErrors(unittest.TestCase):
    def test_invalid_as_of(self) -> None:
        for as_of in ("", "21/12/2026", 20261221):
            with self.subTest(as_of=as_of), self.assertRaises(ValueError):
                audit_deprecation_usage([], CATALOG, as_of=as_of)  # type: ignore[arg-type]

    def test_invalid_removal_date(self) -> None:
        catalog = [{"symbol": "old.fetch", "removal_date": "soon"}]
        with self.assertRaisesRegex(ValueError, "old.fetch removal date"):
            audit_deprecation_usage([], catalog, as_of=AS_OF)

    def test_duplicate_catalog_symbol(self) -> None:
        catalog = [{"symbol": "old.fetch"}, {"symbol": "old.fetch "}]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_deprecation_usage([], catalog, as_of=AS_OF)

    def test_missing_symbols(self) -> None:
        with self.assertRaisesRegex(ValueError, "catalog entry has no symbol"):
            audit_deprecation_usage([], [{"replacement": "x"}], as_of=AS_OF)
        with self.assertRaisesRegex(ValueError, "usage has no symbol"):
            audit_deprecation_usage([{"symbol": " "}], CATALOG, as_of=AS_OF)

    def test_non_string_replacement(self) -> None:
        with self.assertRaisesRegex(ValueError, "replacement must be a string"):
            audit_deprecation_usage([], [{"symbol": "a", "replacement": 3}], as_of=AS_OF)

    def test_invalid_counts(self) -> None:
        for count in (0, -1, 1.5, "2", True, None):
            usages = [{"symbol": "old.fetch", "count": count}]
            with self.subTest(count=count), self.assertRaises(ValueError):
                audit_deprecation_usage(usages, CATALOG, as_of=AS_OF)


if __name__ == "__main__":
    unittest.main()
