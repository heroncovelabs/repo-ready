import unittest

from repo_ready.http_cache_validator_d26o7b_111 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_values_and_field_name_arguments(self) -> None:
        cc = parse_cache_control('max-age="300", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_empty_and_missing_headers(self) -> None:
        for header in (None, "", " , ,"):
            cc = parse_cache_control(header)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=5, baz")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_first_valid_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(
            parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS
        )


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, {"max-age", "s-maxage", "stale-while-revalidate"}
        )
        self.assertTrue(cc.no_store)

    def test_missing_argument_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, {"max-age"})
        self.assertEqual(parse_cache_control("max-age=").malformed, {"max-age"})

    def test_parse_delta_seconds_rejects_bad_values(self) -> None:
        for value in (None, "", "-5", "+5", "1e3", "3.0", "ten", '"-1"'):
            self.assertIsNone(parse_delta_seconds(value), value)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-10", age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_max_age_ignores_expires(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, expires=1100, date=1000), 0)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=600", age=10, request="max-age=soon")
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        age = current_age(
            date=1000, request_time=1000, response_time=1000, now=1010, age="-3"
        )
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_falls_back_to_expires_minus_date(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(cc, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc9111_age_calculation(self) -> None:
        age = current_age(
            date=995, request_time=1000, response_time=1002, now=1050, age="10"
        )
        # corrected_initial_age = max(7, 10 + 2) = 12; resident_time = 48.
        self.assertEqual(age, 60)

    def test_apparent_age_dominates_when_larger(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide("max-age=60", age=30)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=120, shared=True).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, age=120).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, s-maxage=600, public, immutable, stale-while-revalidate=60, no-store"
        self.assertEqual(decide(header, age=0).action, CacheAction.BYPASS)
        self.assertEqual(decide(header, age=0, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(
            decide("max-age=600", age=0, request="No-Store, no-cache").action,
            CacheAction.BYPASS,
        )

    def test_private_response_bypasses_shared_cache(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(header, age=0, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(decide(header, age=0).action, CacheAction.STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, age=60).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(header, age=89).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(header, age=90).action, CacheAction.REVALIDATE)

    def test_must_revalidate_disables_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(header, age=70).action, CacheAction.REVALIDATE)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        decision = decide("max-age=60, stale-while-revalidate=-5", age=70)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", age=0).action, CacheAction.REVALIDATE)

    def test_request_no_cache_and_immutable(self) -> None:
        self.assertEqual(
            decide("max-age=600", age=10, request="no-cache").action,
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=600, immutable", age=10, request="no-cache").action,
            CacheAction.STORE_FRESH,
        )
        self.assertEqual(
            decide("max-age=600, immutable", age=700, request="no-cache").action,
            CacheAction.REVALIDATE,
        )

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(
            decide("max-age=600", age=100, request="max-age=50").action,
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=600", age=40, request="max-age=50").action,
            CacheAction.STORE_FRESH,
        )

    def test_accepts_parsed_cache_control(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, age=1).action, CacheAction.STORE_FRESH)

    def test_without_freshness_information_revalidates(self) -> None:
        self.assertEqual(decide(None, age=0).action, CacheAction.REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        header = "s-maxage=30, max-age=10, stale-while-revalidate=5"
        first = decide(header, age=32, shared=True)
        self.assertEqual(first, decide(header, age=32, shared=True))
        self.assertEqual(first.action, CacheAction.SERVE_STALE)

    def test_negative_age_argument_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1)


if __name__ == "__main__":
    unittest.main()
