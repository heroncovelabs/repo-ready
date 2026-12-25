import unittest

from repo_ready.http_cache_validator_d25o4_023 import (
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

NO_REQUEST = CacheControl()


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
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
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=7")
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, ())

    def test_large_values_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertIsNone(parse_delta_seconds("-42"))
        self.assertIsNone(parse_delta_seconds("4e2"))
        self.assertIsNone(parse_delta_seconds(None))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="unterminated', "==,,=", "\x00\xff", "s-maxage=1 2"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=-10")
        decision = decide(NO_REQUEST, response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_only_matters_to_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(decide(NO_REQUEST, response, age=1, shared=True).action, REVALIDATE)
        self.assertEqual(decide(NO_REQUEST, response, age=1, shared=False).action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_disables_serving_stale(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=-5")
        self.assertEqual(decide(NO_REQUEST, response, age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=12, shared=False).action, REVALIDATE)

    def test_malformed_request_directive_forces_revalidation(self) -> None:
        request = parse_cache_control("max-age=soon")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=1, shared=False).action, REVALIDATE)

    def test_malformed_age_header_ignored(self) -> None:
        age = current_age(
            age_header="-3", date_value=100, request_time=100, response_time=100, now=110
        )
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 10)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=300")
        self.assertEqual(decide(NO_REQUEST, response, age=60, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=60, shared=False).action, REVALIDATE)

    def test_no_lifetime_means_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            age_header="30", date_value=1000, request_time=1000, response_time=1002, now=1010
        )
        # corrected_age_value = 30 + 2; resident_time = 8.
        self.assertEqual(age, 40)

    def test_apparent_age_used_when_larger(self) -> None:
        age = current_age(
            age_header=None, date_value=900, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(
            age_header=None, date_value=2000, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "max-age=600, s-maxage=600, public, immutable, stale-while-revalidate=60, no-store"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(NO_REQUEST, response, age=0, shared=shared).action, BYPASS)
        request = parse_cache_control("no-store")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, fresh, age=0, shared=False).action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        response = parse_cache_control("no-cache, no-store")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, STORE_FRESH)

    def test_private_wins_over_public(self) -> None:
        response = parse_cache_control("public, private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True).action, BYPASS)

    def test_authorized_request_needs_public_in_shared_cache(self) -> None:
        plain = parse_cache_control("max-age=60")
        public = parse_cache_control("public, max-age=60")
        self.assertEqual(
            decide(NO_REQUEST, plain, age=0, shared=True, authorized=True).action, BYPASS
        )
        self.assertEqual(
            decide(NO_REQUEST, public, age=0, shared=True, authorized=True).action, STORE_FRESH
        )
        self.assertEqual(
            decide(NO_REQUEST, plain, age=0, shared=False, authorized=True).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable(self) -> None:
        request = parse_cache_control("no-cache")
        mutable = parse_cache_control("max-age=60")
        immutable = parse_cache_control("max-age=60, immutable")
        self.assertEqual(decide(request, mutable, age=1, shared=False).action, REVALIDATE)
        self.assertEqual(decide(request, immutable, age=1, shared=False).action, STORE_FRESH)

    def test_request_max_age_limits_reuse(self) -> None:
        request = parse_cache_control("max-age=5")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=10, shared=False).action, REVALIDATE)
        self.assertEqual(decide(request, response, age=3, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NO_REQUEST, response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_ignored_with_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(request, response, age=70, shared=False).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        response = parse_cache_control("max-age=60")
        decision = decide(NO_REQUEST, response, age=61, shared=True)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.reasons, ("response is stale",))

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(NO_REQUEST, response, age=75, shared=True)
        self.assertEqual(first, decide(NO_REQUEST, response, age=75, shared=True))


if __name__ == "__main__":
    unittest.main()
