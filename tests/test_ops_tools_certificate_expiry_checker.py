import json
import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.ops_tools_certificate_expiry_checker import (
    DEFAULT_HORIZONS,
    check_certificate,
    check_certificates,
    parse_validity_date,
    render_markdown,
)

NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class TestParseValidityDate(unittest.TestCase):
    def test_openssl_text_with_prefix(self) -> None:
        self.assertEqual(parse_validity_date("notAfter=Jan  5 12:00:00 2027 GMT"), utc(2027, 1, 5, 12, 0, 0))
        self.assertEqual(parse_validity_date("notBefore=Dec 31 23:59:59 2026 GMT"), utc(2026, 12, 31, 23, 59, 59))

    def test_openssl_text_without_zone_or_prefix(self) -> None:
        self.assertEqual(parse_validity_date("feb 28 01:02:03 2027"), utc(2027, 2, 28, 1, 2, 3))

    def test_iso_variants(self) -> None:
        self.assertEqual(parse_validity_date("2027-01-05"), utc(2027, 1, 5))
        self.assertEqual(parse_validity_date("2027-01-05T12:00:00Z"), utc(2027, 1, 5, 12))
        self.assertEqual(parse_validity_date("2027-01-05T12:00:00"), utc(2027, 1, 5, 12))
        self.assertEqual(parse_validity_date("2027-01-05 14:00+02:00"), utc(2027, 1, 5, 12))

    def test_asn1_times(self) -> None:
        self.assertEqual(parse_validity_date("270105120000Z"), utc(2027, 1, 5, 12))
        self.assertEqual(parse_validity_date("991231235959Z"), utc(1999, 12, 31, 23, 59, 59))
        self.assertEqual(parse_validity_date("20270105120000Z"), utc(2027, 1, 5, 12))

    def test_datetime_and_date_objects(self) -> None:
        offset = timezone(timedelta(hours=-5))
        self.assertEqual(parse_validity_date(datetime(2027, 1, 5, 7, tzinfo=offset)), utc(2027, 1, 5, 12))
        self.assertEqual(parse_validity_date(datetime(2027, 1, 5, 7)), utc(2027, 1, 5, 7))
        self.assertEqual(parse_validity_date(date(2027, 1, 5)), utc(2027, 1, 5))

    def test_result_is_always_utc(self) -> None:
        self.assertIs(parse_validity_date("2027-01-05").tzinfo, timezone.utc)

    def test_invalid_strings(self) -> None:
        for bad in ("", "   ", "notAfter=", "soon", "Foo  5 12:00:00 2027 GMT", "Feb 30 00:00:00 2027 GMT",
                    "2027-13-01", "271305120000Z", "2027/01/05"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_validity_date(bad)

    def test_invalid_types(self) -> None:
        for bad in (None, 20270105, 1.5, ["2027-01-05"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_validity_date(bad)  # type: ignore[arg-type]


class TestCheckCertificate(unittest.TestCase):
    def status(self, delta: timedelta, **kwargs: object):
        return check_certificate("public-repo.example.com", NOW + delta, now=NOW, **kwargs)  # type: ignore[arg-type]

    def test_default_horizons(self) -> None:
        self.assertEqual(DEFAULT_HORIZONS, (30, 14, 7))

    def test_ok_beyond_widest_horizon(self) -> None:
        result = self.status(timedelta(days=31))
        self.assertEqual((result.status, result.horizon, result.days_remaining), ("ok", None, 31))

    def test_horizon_boundaries(self) -> None:
        cases = [
            (timedelta(days=30, seconds=1), None),
            (timedelta(days=30), 30),
            (timedelta(days=15), 30),
            (timedelta(days=14, seconds=1), 30),
            (timedelta(days=14), 14),
            (timedelta(days=8), 14),
            (timedelta(days=7), 7),
            (timedelta(seconds=1), 7),
        ]
        for delta, horizon in cases:
            with self.subTest(delta=delta):
                result = self.status(delta)
                self.assertEqual(result.horizon, horizon)
                self.assertEqual(result.status, "ok" if horizon is None else "renew")

    def test_expired(self) -> None:
        for delta in (timedelta(0), timedelta(seconds=-1), timedelta(days=-400)):
            with self.subTest(delta=delta):
                result = self.status(delta)
                self.assertEqual((result.status, result.horizon), ("expired", None))
        self.assertEqual(self.status(timedelta(hours=-1)).days_remaining, -1)
        self.assertEqual(self.status(timedelta(days=-3)).days_remaining, -3)

    def test_days_remaining_floors_partial_days(self) -> None:
        self.assertEqual(self.status(timedelta(days=6, hours=23)).days_remaining, 6)

    def test_not_yet_valid(self) -> None:
        result = self.status(timedelta(days=90), not_before=NOW + timedelta(days=1))
        self.assertEqual(result.status, "not_yet_valid")
        self.assertEqual(result.not_before, NOW + timedelta(days=1))

    def test_not_before_in_past_is_fine(self) -> None:
        result = self.status(timedelta(days=10), not_before="2026-01-01")
        self.assertEqual((result.status, result.horizon), ("renew", 14))

    def test_custom_horizons_any_order(self) -> None:
        result = self.status(timedelta(days=50), horizons=[7, 60, 90])
        self.assertEqual(result.horizon, 60)

    def test_now_with_other_offset(self) -> None:
        local_now = NOW.astimezone(timezone(timedelta(hours=9)))
        result = check_certificate("private-repo.internal", "2027-01-04T12:00:00Z", now=local_now)
        self.assertEqual((result.days_remaining, result.horizon), (14, 14))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            check_certificate("", "2027-01-05", now=NOW)
        with self.assertRaises(ValueError):
            check_certificate(None, "2027-01-05", now=NOW)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_certificate("a", "2027-01-05", now=datetime(2026, 12, 21))
        with self.assertRaises(TypeError):
            check_certificate("a", "2027-01-05", now="2026-12-21")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_certificate("a", "2027-01-05", now=NOW, not_before="2027-02-01")
        with self.assertRaises(ValueError):
            check_certificate("a", "not a date", now=NOW)

    def test_invalid_horizons(self) -> None:
        for horizons, error in (
            ((), ValueError),
            ((30, 0), ValueError),
            ((30, -7), ValueError),
            ((30, 30), ValueError),
            ((30, 7.5), TypeError),
            ((30, True), TypeError),
        ):
            with self.subTest(horizons=horizons), self.assertRaises(error):
                check_certificate("a", "2027-01-05", now=NOW, horizons=horizons)  # type: ignore[arg-type]


class TestCheckCertificates(unittest.TestCase):
    ENTRIES = [
        {"name": "public-repo-ok", "not_after": "2027-06-01T00:00:00Z"},
        {"name": "private-repo-week", "not_after": "Dec 25 00:00:00 2026 GMT"},
        {"name": "public-repo-fortnight", "not_after": "270101000000Z"},
        {"name": "private-repo-month", "not_after": "2027-01-15"},
        {"name": "graded-expired", "not_after": "2026-12-01"},
        {"name": "graded-future", "not_after": "2027-12-01", "not_before": "2027-01-01"},
    ]

    def test_report_ordering_and_summary(self) -> None:
        report = check_certificates(self.ENTRIES, now=NOW)
        names = [c["name"] for c in report["certificates"]]
        self.assertEqual(
            names,
            [
                "graded-expired",
                "private-repo-week",
                "public-repo-fortnight",
                "private-repo-month",
                "public-repo-ok",
                "graded-future",
            ],
        )
        horizons = {c["name"]: c["horizon"] for c in report["certificates"]}
        self.assertEqual(horizons["private-repo-week"], 7)
        self.assertEqual(horizons["public-repo-fortnight"], 14)
        self.assertEqual(horizons["private-repo-month"], 30)
        self.assertIsNone(horizons["graded-expired"])
        self.assertEqual(report["now"], "2026-12-21T12:00:00Z")
        self.assertEqual(report["horizons"], [30, 14, 7])
        self.assertEqual(
            report["summary"],
            {
                "total": 6,
                "expired": 1,
                "not_yet_valid": 1,
                "renew": 3,
                "ok": 1,
                "within_horizon": {"30": 3, "14": 2, "7": 1},
            },
        )

    def test_report_is_json_serializable_and_deterministic(self) -> None:
        first = check_certificates(self.ENTRIES, now=NOW)
        second = check_certificates(list(reversed(self.ENTRIES)), now=NOW)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        cert = first["certificates"][-1]
        self.assertEqual(cert["not_before"], "2027-01-01T00:00:00Z")
        self.assertIsNone(first["certificates"][0]["not_before"])

    def test_same_expiry_sorted_by_name(self) -> None:
        report = check_certificates(
            [{"name": "b", "not_after": "2027-01-05"}, {"name": "a", "not_after": "2027-01-05"}], now=NOW
        )
        self.assertEqual([c["name"] for c in report["certificates"]], ["a", "b"])

    def test_empty_batch(self) -> None:
        report = check_certificates([], now=NOW)
        self.assertEqual(report["certificates"], [])
        self.assertEqual(report["summary"]["total"], 0)

    def test_invalid_entries(self) -> None:
        with self.assertRaises(TypeError):
            check_certificates(["2027-01-05"], now=NOW)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            check_certificates([{"name": "a"}], now=NOW)
        with self.assertRaises(ValueError):
            check_certificates([{"not_after": "2027-01-05"}], now=NOW)
        with self.assertRaises(ValueError):
            check_certificates(
                [{"name": "a", "not_after": "2027-01-05"}, {"name": " a ", "not_after": "2027-02-05"}], now=NOW
            )
        with self.assertRaises(ValueError):
            check_certificates([], now=datetime(2026, 12, 21))
        with self.assertRaises(ValueError):
            check_certificates([], now=NOW, horizons=[])


class TestRenderMarkdown(unittest.TestCase):
    def test_table_and_signature(self) -> None:
        report = check_certificates(
            [
                {"name": "public-repo.example.com", "not_after": "2027-01-04T12:00:00Z"},
                {"name": "private-repo.internal", "not_after": "2027-06-01"},
            ],
            now=NOW,
        )
        text = render_markdown(report)
        self.assertIn("Checked at 2026-12-21T12:00:00Z against horizons 30d, 14d, 7d.", text)
        self.assertIn("| public-repo.example.com | 2027-01-04T12:00:00Z | 14 | 14d | renew |", text)
        self.assertIn("| private-repo.internal | 2027-06-01T00:00:00Z | 161 | - | ok |", text)
        self.assertTrue(text.rstrip().endswith("— The Ormas team"))

    def test_empty_report(self) -> None:
        text = render_markdown(check_certificates([], now=NOW))
        self.assertIn("No certificates to check.", text)
        self.assertIn("The Ormas team", text)


if __name__ == "__main__":
    unittest.main()
