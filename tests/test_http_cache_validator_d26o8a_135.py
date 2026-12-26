import unittest

from repo_ready.http_cache_validator_d26o8a_135 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=soon"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, max-age=30")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds("99999999999"), 2**31)
        for bad in (None, "", "-5", "+5", "1e3", "3.0", "٣", '""'):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=500, date=0), 0)
        decision = decide(cc, shared=False, age=1, lifetime=0)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1010, date=995, age=3
        )
        # apparent 7, corrected age 3 + 2 = 5, initial 7, resident 8.
        self.assertEqual(age, 15)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=990, date=2000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        cc = parse_cache_control("max-age=60")
        decision = decide(cc, shared=False, age=10, lifetime=60)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        shared = decide(
            cc, shared=True, age=50, lifetime=freshness_lifetime(cc, shared=True)
        )
        private = decide(
            cc, shared=False, age=50, lifetime=freshness_lifetime(cc, shared=False)
        )
        self.assertEqual(shared.action, STORE_FRESH)
        self.assertEqual(private.action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("no-store, max-age=600, no-cache, immutable")
        self.assertEqual(decide(cc, shared=False, age=0, lifetime=600).action, BYPASS)
        request = parse_cache_control("no-store")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(fresh, request, shared=True, age=0, lifetime=600).action, BYPASS
        )

    def test_private_bypasses_only_shared_caches(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, shared=True, age=0, lifetime=60).action, BYPASS)
        self.assertEqual(
            decide(cc, shared=False, age=0, lifetime=60).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates(self) -> None:
        cc = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(cc, shared=False, age=0, lifetime=60).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide(cc, shared=False, age=70, lifetime=60).action, SERVE_STALE
        )
        self.assertEqual(
            decide(cc, shared=False, age=90, lifetime=60).action, REVALIDATE
        )

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        cc = parse_cache_control(
            "max-age=60, stale-while-revalidate=30, must-revalidate"
        )
        self.assertEqual(decide(cc, shared=False, age=70, lifetime=60).action, REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_for_shared_caches(self) -> None:
        cc = parse_cache_control("s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, shared=True, age=70, lifetime=60).action, REVALIDATE)

    def test_request_no_cache_and_immutable(self) -> None:
        request = parse_cache_control("No-Cache")
        plain = parse_cache_control("max-age=600")
        pinned = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            decide(plain, request, shared=False, age=5, lifetime=600).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(pinned, request, shared=False, age=5, lifetime=600).action,
            STORE_FRESH,
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        request = parse_cache_control("max-age=5")
        cc = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(cc, request, shared=False, age=10, lifetime=600).action,
            REVALIDATE,
        )

    def test_invalid_arguments_raise(self) -> None:
        cc = CacheControl()
        with self.assertRaises(ValueError):
            decide(cc, shared=False, age=-1, lifetime=0)
        with self.assertRaises(ValueError):
            decide(cc, shared=False, age=0, lifetime=-1)


if __name__ == "__main__":
    unittest.main()
