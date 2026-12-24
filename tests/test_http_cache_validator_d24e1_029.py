import unittest

from repo_ready.http_cache_validator_d24e1_029 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_missing_or_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('max-age="300", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-revalidate, foo=bar, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.invalid, ())

    def test_overflow_is_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_and_odd_values_rejected(self) -> None:
        for header in ("max-age", "max-age=", "max-age= ", 'max-age=""', "max-age=+5", "max-age=٣"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,=="unterminated, max-age=60')
        self.assertIsNone(cc.max_age)

    def test_malformed_lifetime_is_treated_as_stale(self) -> None:
        response = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(CacheControl(), response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(CacheControl(), response, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(CacheControl(), response, age=120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(age_value=10, date_value=995, request_time=998, response_time=1000, now=1030)
        # apparent 5, corrected age 12, resident 30
        self.assertEqual(age, 42)

    def test_clock_skew_and_negative_age_clamped(self) -> None:
        age = current_age(age_value=-50, date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, stale-while-revalidate=60, immutable, public")
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(CacheControl(), response, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, age=0, shared=False).action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        response = parse_cache_control("no-cache, no-store")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, BYPASS)

    def test_private_response_shared_vs_private_cache(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, age=0, shared=False).action, REVALIDATE)

    def test_immutable_fresh_ignores_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(request, response, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(request, response, age=700, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(parse_cache_control("max-age=30"), response, age=60, shared=False).action, REVALIDATE)
        self.assertEqual(decide(parse_cache_control("max-age=0"), response, age=0, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(CacheControl(), response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(CacheControl(), response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(CacheControl(), response, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(CacheControl(), response, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100, stale-while-revalidate=20")
        self.assertEqual(decide(CacheControl(), response, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(CacheControl(), response, age=110, shared=False).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=-30")
        self.assertEqual(decide(CacheControl(), response, age=70, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        request = parse_cache_control("max-age=100")
        response = parse_cache_control("s-maxage=50, stale-while-revalidate=10")
        first = decide(request, response, age=55, shared=True)
        self.assertEqual(first, decide(request, response, age=55, shared=True))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
