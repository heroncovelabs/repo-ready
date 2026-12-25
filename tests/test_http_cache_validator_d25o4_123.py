import unittest
from datetime import datetime, timedelta, timezone

from repo_ready import http_cache_validator_d25o4_123 as hc
from repo_ready.http_cache_validator_d25o4_123 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)

T0 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in hc.__all__:
            self.assertTrue(hasattr(hc, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParse(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        cc = parse_cache_control("MAX-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Private")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_case_insensitive_swr_immutable_public(self) -> None:
        cc = parse_cache_control("Stale-While-Revalidate=15, IMMUTABLE, Public")
        self.assertEqual(cc.stale_while_revalidate, 15)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.public)

    def test_all_directives(self) -> None:
        cc = parse_cache_control("public, max-age=5, stale-while-revalidate=30, immutable, must-revalidate")
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertEqual(cc.malformed, ())

    def test_quoted_age(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_zero_age_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_negative_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_non_integer_age_is_malformed(self) -> None:
        for value in ["max-age=1.5", "max-age=abc", "max-age=", "max-age", "s-maxage=1e3"]:
            with self.subTest(value=value):
                cc = parse_cache_control(value)
                self.assertIsNone(cc.max_age if "max-age" in value else cc.s_maxage)
                self.assertTrue(cc.malformed)

    def test_conflicting_repeated_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_agreeing_repeated_age_is_valid(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_invalid_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(42)  # type: ignore[arg-type]

    def test_parse_age_header(self) -> None:
        self.assertEqual(parse_age_header("15"), 15)
        self.assertEqual(parse_age_header(" 0 "), 0)
        self.assertIsNone(parse_age_header("-1"))
        self.assertIsNone(parse_age_header("2.0"))
        self.assertIsNone(parse_age_header("soon"))
        self.assertIsNone(parse_age_header(""))
        self.assertIsNone(parse_age_header(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_for_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60"), 60)

    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(header, shared=True), 300)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_s_maxage_zero_for_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=0", shared=True), 0)

    def test_s_maxage_only_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=300", shared=False), 0)
        self.assertEqual(freshness_lifetime("s-maxage=300", shared=True), 300)

    def test_expires_minus_date(self) -> None:
        lifetime = freshness_lifetime(
            None,
            date="Mon, 01 Jan 2024 12:00:00 GMT",
            expires="Mon, 01 Jan 2024 12:10:00 GMT",
        )
        self.assertEqual(lifetime, 600)

    def test_expires_in_past_gives_zero(self) -> None:
        lifetime = freshness_lifetime(
            "",
            date="Mon, 01 Jan 2024 12:10:00 GMT",
            expires="Mon, 01 Jan 2024 12:00:00 GMT",
        )
        self.assertEqual(lifetime, 0)

    def test_missing_or_bad_date_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(None, expires="Mon, 01 Jan 2024 12:10:00 GMT"), 0)
        self.assertEqual(
            freshness_lifetime(None, date="not a date", expires="Mon, 01 Jan 2024 12:10:00 GMT"), 0
        )

    def test_malformed_max_age_falls_back_to_expires(self) -> None:
        lifetime = freshness_lifetime(
            "max-age=-1",
            date="Mon, 01 Jan 2024 12:00:00 GMT",
            expires="Mon, 01 Jan 2024 12:00:30 GMT",
        )
        self.assertEqual(lifetime, 30)


class TestCurrentAge(unittest.TestCase):
    def age(self, **overrides: object) -> int:
        kwargs = {
            "age_value": None,
            "date_value": None,
            "request_time": T0,
            "response_time": T0,
            "now": T0,
        }
        kwargs.update(overrides)
        return current_age(**kwargs)  # type: ignore[arg-type]

    def test_zero_when_nothing_elapsed(self) -> None:
        self.assertEqual(self.age(), 0)

    def test_resident_time_counts(self) -> None:
        self.assertEqual(self.age(now=T0 + timedelta(seconds=45)), 45)

    def test_age_header_counts(self) -> None:
        self.assertEqual(self.age(age_value=30), 30)

    def test_apparent_age_from_date(self) -> None:
        self.assertEqual(self.age(date_value=T0 - timedelta(seconds=20)), 20)

    def test_larger_of_apparent_and_corrected_age_wins(self) -> None:
        self.assertEqual(self.age(age_value=5, date_value=T0 - timedelta(seconds=20)), 20)
        self.assertEqual(self.age(age_value=50, date_value=T0 - timedelta(seconds=20)), 50)

    def test_response_delay_added_to_age_header(self) -> None:
        age = self.age(
            age_value=10,
            request_time=T0 - timedelta(seconds=4),
            response_time=T0,
        )
        self.assertEqual(age, 14)

    def test_clock_skew_clamped(self) -> None:
        self.assertEqual(self.age(date_value=T0 + timedelta(seconds=100)), 0)

    def test_negative_age_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.age(age_value=-1)

    def test_non_datetime_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.age(now="2024-01-01")


class TestDecide(unittest.TestCase):
    def test_fresh_response_stored(self) -> None:
        d = decide(None, "max-age=60", age=10, lifetime=60)
        self.assertEqual((d.action, d.freshness_lifetime, d.age), ("store_fresh", 60, 10))

    def test_exactly_at_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=60, lifetime=60).action, "revalidate")

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=61, lifetime=60).action, "revalidate")

    def test_s_maxage_shared_uses_its_lifetime(self) -> None:
        response = "max-age=60, s-maxage=300"
        lifetime = freshness_lifetime(response, shared=True)
        self.assertEqual(decide(None, response, shared=True, age=120, lifetime=lifetime).action, "store_fresh")
        lifetime = freshness_lifetime(response, shared=False)
        self.assertEqual(decide(None, response, shared=False, age=120, lifetime=lifetime).action, "revalidate")

    def test_no_store_wins_over_everything(self) -> None:
        self.assertEqual(decide("no-store", "max-age=60", age=0, lifetime=60).action, "bypass")
        self.assertEqual(decide(None, "no-store, max-age=60", age=0, lifetime=60).action, "bypass")
        self.assertEqual(
            decide("no-store", "max-age=60, stale-while-revalidate=99", age=61, lifetime=60).action,
            "bypass",
        )

    def test_private_bypasses_shared_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0, lifetime=60).action, "bypass")
        self.assertEqual(decide(None, "private, max-age=60", shared=False, age=0, lifetime=60).action, "store_fresh")

    def test_request_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=60", age=0, lifetime=60).action, "revalidate")

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", age=0, lifetime=60).action, "revalidate")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, age=70, lifetime=60).action, "serve_stale")
        self.assertEqual(decide(None, response, age=89, lifetime=60).action, "serve_stale")

    def test_stale_while_revalidate_window_boundary(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        d = decide(None, response, age=90, lifetime=60)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "stale")

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(None, response, age=70, lifetime=60).action, "revalidate")

    def test_immutable_fresh_is_stored(self) -> None:
        self.assertEqual(decide(None, "max-age=31536000, immutable", age=1, lifetime=31536000).action, "store_fresh")

    def test_malformed_directives_do_not_crash(self) -> None:
        d = decide("max-age=-1", "max-age=abc, stale-while-revalidate=x", age=0, lifetime=0)
        self.assertEqual(d.action, "revalidate")

    def test_negative_age_or_lifetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(None, None, age=-1, lifetime=0)
        with self.assertRaises(ValueError):
            decide(None, None, age=0, lifetime=-1)
        with self.assertRaises(ValueError):
            decide(None, None, age=True, lifetime=0)


if __name__ == "__main__":
    unittest.main()
