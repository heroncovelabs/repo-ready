import unittest

from repo_ready.http_cache_validator_d27o10c_009 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

NO_REQUEST = CacheControl()


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, IMMUTABLE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_qualified_forms_keep_field_names(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Id", private="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ("set-cookie", "x-id"))
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, ("authorization",))

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_first_valid_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=5, x-ext")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.invalid, ())


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "1e3", '"-5"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(len(cc.invalid), 1)

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age=="1", "unterminated, =, ,,=5')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(NO_REQUEST, response, shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        response = parse_cache_control("max-age=1.5")
        lifetime = freshness_lifetime(response, shared=False, date=0, expires=600)
        self.assertEqual(lifetime, 0)

    def test_valid_duplicate_overrides_malformed(self) -> None:
        response = parse_cache_control("max-age=abc, max-age=60")
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for value in ("-3", "2.5", "soon", None):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))
                age = current_age(
                    request_time=100, response_time=100, now=110, age_header=value
                )
                self.assertEqual(age, 10)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_expires_minus_date_fallback(self) -> None:
        response = CacheControl()
        self.assertEqual(
            freshness_lifetime(response, shared=False, date=1000, expires=1300), 300
        )
        self.assertEqual(
            freshness_lifetime(response, shared=False, date=1000, expires=900), 0
        )

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1010,
            date=995,
            age_header="5",
        )
        # apparent_age = 7, corrected_age_value = 5 + 2 = 7, resident = 8
        self.assertEqual(age, 15)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(
            request_time=1000, response_time=1001, now=1001, date=1001, age_header="100"
        )
        self.assertEqual(age, 101)

    def test_clock_skew_never_goes_negative(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1000, date=2000)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        response = parse_cache_control("max-age=60")
        decision = decide(NO_REQUEST, response, shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_is_revalidated(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=60).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        )
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=0).action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(request, response, shared=False, age=0).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, STORE_FRESH)

    def test_response_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, REVALIDATE)

    def test_request_no_cache_forces_revalidation(self) -> None:
        request = parse_cache_control("No-Cache")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, shared=False, age=0).action, REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        request = parse_cache_control("max-age=5")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide(request, response, shared=False, age=5).action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=-5")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, shared=False, age=10).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(request, response, shared=False, age=0).action, STORE_FRESH)
        self.assertEqual(decide(request, response, shared=False, age=600).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        cases = {59: STORE_FRESH, 60: SERVE_STALE, 90: SERVE_STALE, 91: REVALIDATE}
        for age, expected in cases.items():
            with self.subTest(age=age):
                decision = decide(NO_REQUEST, response, shared=False, age=age)
                self.assertEqual(decision.action, expected)

    def test_stale_while_revalidate_not_used_when_client_requires_revalidation(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(request, response, shared=False, age=70).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=-30")
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=70).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("s-maxage=30, max-age=10, stale-while-revalidate=5")
        first = decide(NO_REQUEST, response, shared=True, age=33)
        second = decide(NO_REQUEST, response, shared=True, age=33)
        self.assertEqual(first, second)
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
