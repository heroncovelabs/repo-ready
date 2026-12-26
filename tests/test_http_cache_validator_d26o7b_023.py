import unittest

from repo_ready.http_cache_validator_d26o7b_023 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)

NO_REQUEST = CacheControl()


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

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="90", private="Set-Cookie, X-Id", public')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, x-custom=1, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", '"-5"', "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,="unterminated, max-age==3, ;;')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        decision = decide(NO_REQUEST, response, 0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=oops")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, 10, shared=False).action, STORE_FRESH)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(NO_REQUEST, response, 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, 120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(public=True), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1100,
            date_value=995,
            age_value=5,
        )
        # apparent_age=7, corrected_age_value=7, resident_time=98
        self.assertEqual(age, 105)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(request_time=0, response_time=1, now=11, age_value=50)
        self.assertEqual(age, 61)

    def test_clock_skew_never_produces_negative_age(self) -> None:
        age = current_age(
            request_time=100, response_time=100, now=100, date_value=500, age_value=-3
        )
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(NO_REQUEST, response, 0, shared=shared)
                self.assertEqual(decision.action, BYPASS)
                self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, 0, shared=False).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, 1, shared=True).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, 1, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(NO_REQUEST, response, 0, shared=False).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("no-cache")
        max_age = parse_cache_control("max-age=10")
        self.assertEqual(decide(no_cache, response, 0, shared=False).action, REVALIDATE)
        self.assertEqual(decide(max_age, response, 20, shared=False).action, REVALIDATE)
        self.assertEqual(decide(max_age, response, 5, shared=False).action, STORE_FRESH)

    def test_fresh_immutable_ignores_request_revalidation(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        self.assertEqual(decide(request, response, 30, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(request, response, 700, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        actions = [
            decide(NO_REQUEST, response, age, shared=True).action
            for age in (59, 60, 89, 90)
        ]
        self.assertEqual(actions, [STORE_FRESH, SERVE_STALE, SERVE_STALE, REVALIDATE])

    def test_stale_while_revalidate_respects_request_no_cache(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(request, response, 70, shared=False).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=-5")
        self.assertEqual(decide(NO_REQUEST, response, 70, shared=False).action, REVALIDATE)

    def test_decision_reports_lifetime_and_age(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=120")
        decision = decide(NO_REQUEST, response, 42.5, shared=True)
        self.assertEqual(decision.freshness_lifetime, 120)
        self.assertEqual(decision.current_age, 42.5)
        self.assertEqual(decision.reason, "fresh")

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(NO_REQUEST, response, 75, shared=True)
        self.assertEqual(first, decide(NO_REQUEST, response, 75, shared=True))


if __name__ == "__main__":
    unittest.main()
