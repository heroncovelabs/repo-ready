import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.ops_tools_backup_freshness_checker import (
    EMPTY,
    FRESH,
    FUTURE,
    MISSING,
    STALE,
    BackupRecord,
    check_backup_freshness,
)

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def rec(db: str, age: int, size: int = 100) -> BackupRecord:
    return BackupRecord(db, NOW - timedelta(seconds=age), size)


class TestFreshness(unittest.TestCase):
    def one(self, backups, rpo=3600):
        return check_backup_freshness(backups, {"db": rpo}, NOW).results[0]

    def test_fresh(self) -> None:
        r = self.one([rec("db", 60)])
        self.assertEqual((r.status, r.age_seconds, r.size_bytes), (FRESH, 60, 100))

    def test_boundary(self) -> None:
        self.assertEqual(self.one([rec("db", 3600)]).status, FRESH)
        self.assertEqual(self.one([rec("db", 3601)]).status, STALE)

    def test_empty(self) -> None:
        self.assertEqual(self.one([rec("db", 10, 0)]).status, EMPTY)

    def test_missing(self) -> None:
        r = self.one([rec("other", 10)])
        self.assertEqual(r.status, MISSING)
        self.assertIsNone(r.age_seconds)

    def test_future(self) -> None:
        self.assertEqual(self.one([rec("db", -5)]).status, FUTURE)

    def test_latest_wins(self) -> None:
        r = self.one([rec("db", 9000), rec("db", 30), rec("db", 5000)])
        self.assertEqual((r.status, r.age_seconds), (FRESH, 30))

    def test_latest_empty_not_masked_by_older(self) -> None:
        self.assertEqual(self.one([rec("db", 9000), rec("db", 30, 0)]).status, EMPTY)

    def test_tie_prefers_larger_size(self) -> None:
        self.assertEqual(self.one([rec("db", 30, 0), rec("db", 30, 5)]).status, FRESH)

    def test_timezone_normalized(self) -> None:
        tz = timezone(timedelta(hours=5))
        taken = (NOW - timedelta(seconds=60)).astimezone(tz)
        r = self.one([BackupRecord("db", taken, 1)])
        self.assertEqual(r.age_seconds, 60)

    def test_sorted_and_report_flags(self) -> None:
        report = check_backup_freshness(
            [rec("b", 10), rec("a", 99999), rec("ignored", 1)],
            {"b": 60, "a": 60, "c": 60},
            NOW,
        )
        self.assertEqual([r.database for r in report.results], ["a", "b", "c"])
        self.assertFalse(report.ok)
        self.assertEqual(report.failing, ("a", "c"))

    def test_all_fresh_ok(self) -> None:
        report = check_backup_freshness([rec("db", 1)], {"db": 60}, NOW)
        self.assertTrue(report.ok)
        self.assertEqual(report.failing, ())

    def test_no_databases(self) -> None:
        self.assertTrue(check_backup_freshness([], {}, NOW).ok)

    def test_deterministic(self) -> None:
        a = check_backup_freshness([rec("db", 5)], {"db": 60}, NOW)
        b = check_backup_freshness([rec("db", 5)], {"db": 60}, NOW)
        self.assertEqual(a, b)


class TestInvalid(unittest.TestCase):
    def test_naive_now(self) -> None:
        with self.assertRaises(ValueError):
            check_backup_freshness([], {}, datetime(2026, 1, 1))

    def test_naive_taken_at(self) -> None:
        bad = BackupRecord("db", datetime(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            check_backup_freshness([bad], {"db": 5}, NOW)

    def test_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            check_backup_freshness([rec("db", 1, -1)], {"db": 5}, NOW)

    def test_bad_size_type(self) -> None:
        with self.assertRaises(ValueError):
            check_backup_freshness([rec("db", 1, True)], {"db": 5}, NOW)

    def test_bad_rpo(self) -> None:
        for bad in (0, -1, float("nan"), float("inf"), True, "10"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                check_backup_freshness([], {"db": bad}, NOW)

    def test_empty_name(self) -> None:
        with self.assertRaises(ValueError):
            check_backup_freshness([], {" ": 5}, NOW)
        with self.assertRaises(ValueError):
            check_backup_freshness([rec("", 1)], {"db": 5}, NOW)

    def test_bad_record_type(self) -> None:
        with self.assertRaises(ValueError):
            check_backup_freshness([("db", NOW, 1)], {"db": 5}, NOW)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
