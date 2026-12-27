import unittest

from repo_ready.http_cache_validator_d27o9a_074 import (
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
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=99, x-custom=1, must-understand")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, frozenset())

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedDirectives(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        for value in ("-1", "1.5", "+3", "", "abc", "٣", '"-5"'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.invalid, frozenset({"max-age", "s-maxage"}))

    def test_directive_missing_value_is_invalid(self) -> None:
        cc = parse_cache_control("stale-while-revalidate, public")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, frozenset({"stale-while-revalidate"}))
        self.assertTrue(cc.public)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=abc", shared=False), 0)
        decision = decide(None, "max-age=-10", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=1.5", "max-age=600", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age="-7")
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(header, shared=True), 300)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        header = "max-age=60, s-maxage=oops"
        self.assertEqual(freshness_lifetime(header, shared=True), 0)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=True, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(None, shared=True, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date=90, age="5")
        # apparent_age=12, corrected_age_value=5+2=7, resident_time=48
        self.assertEqual(age, 60)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=100, age="30")
        self.assertEqual(age, 30)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_action(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(None, header, shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=120).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        self.assertEqual(decide(None, response, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide("NO-STORE", "max-age=600", shared=False, age=0).action, BYPASS)
        self.assertEqual(decide(None, "no-cache, no-store", shared=False, age=0).action, BYPASS)

    def test_private_response_in_shared_vs_private_cache(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, age=0).action, STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(decide("no-cache", "max-age=60", shared=False, age=0).action, REVALIDATE)

    def test_immutable_skips_request_no_cache_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", response, shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(decide("no-cache", response, shared=False, age=700).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=5", "max-age=600", shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=50", "max-age=600", shared=False, age=10).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(None, response, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(None, response, shared=True, age=89).action, SERVE_STALE)
        self.assertEqual(decide(None, response, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_s_maxage_in_shared_cache(self) -> None:
        response = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, shared=True, age=70).action, REVALIDATE)
        # A private cache ignores s-maxage, so the window applies from age 0.
        self.assertEqual(decide(None, response, shared=False, age=10).action, SERVE_STALE)

    def test_decision_is_deterministic(self) -> None:
        args = ("no-cache", "max-age=60, stale-while-revalidate=30")
        first = decide(*args, shared=True, age=70)
        self.assertEqual(first, decide(*args, shared=True, age=70))
        self.assertEqual(first.action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
