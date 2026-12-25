import unittest

from repo_ready.http_cache_validator_d25o5_086 import (
    BYPASS,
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


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC, Must-Revalidate"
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
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("  ,  ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age="90"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=5").max_age, 5)

    def test_huge_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age", "max-age=", "max-age=1 0"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_values_reported_per_directive(self) -> None:
        cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x, max-age=10")
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))
        self.assertEqual(cc.max_age, 10)

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=-1"), age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self) -> None:
        response = parse_cache_control("s-maxage=1.5, max-age=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True).action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        request = parse_cache_control("max-age=oops")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, age=0, shared=False).action, REVALIDATE)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        for value in (None, "", "-3", "4.2", "soon"):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(decide(NO_REQUEST, response, age=300, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=300, shared=False).action, REVALIDATE)

    def test_no_freshness_information_means_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1005, now=1065, age_value=10
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident_time = 60.
        self.assertEqual(age, 73)

    def test_current_age_ignores_clock_skew_and_missing_age(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1030)
        self.assertEqual(age, 30)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, immutable, public")
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(NO_REQUEST, response, age=0, shared=shared)
                self.assertEqual(decision.action, BYPASS)
        request = parse_cache_control("no-store")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, fresh, age=0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_but_not_private_cache(self) -> None:
        response = parse_cache_control("private, max-age=600")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NO_REQUEST, response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=90, shared=False).action, REVALIDATE)

    def test_must_revalidate_disables_serving_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=False).action, REVALIDATE)

    def test_response_no_cache_requires_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("no-cache")
        self.assertEqual(decide(no_cache, response, age=0, shared=False).action, REVALIDATE)
        max_age = parse_cache_control("max-age=10")
        self.assertEqual(decide(max_age, response, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(max_age, response, age=11, shared=False).action, REVALIDATE)

    def test_fresh_immutable_ignores_request_no_cache(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(request, response, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(request, response, age=600, shared=False).action, REVALIDATE)

    def test_decision_carries_lifetime_and_age(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=60"), age=5, shared=True)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 5))
        self.assertEqual(decision.reason, "response is fresh")


if __name__ == "__main__":
    unittest.main()
