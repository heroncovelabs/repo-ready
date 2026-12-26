import unittest

from repo_ready.http_cache_validator_d26o7c_174 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_REQUEST = CacheControl()


class TestParseCacheControl(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("  , ,"), CacheControl())

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-revalidate, x-custom=1, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_huge_value_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", " ", "+3", "1e3", "٣"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertIsNone(parse_delta_seconds(None))
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_malformed_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=abc, stale-while-revalidate, public")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_is_stale(self) -> None:
        response = parse_cache_control("max-age=1.5")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide_cache_action(NO_REQUEST, response, 0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,"unterminated, max-age==5, ==')
        self.assertIsNone(cc.max_age)

    def test_malformed_age_header_ignored(self) -> None:
        age = current_age(age_header="-7", date=100, request_time=100, response_time=100, now=110)
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_action(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        shared = decide_cache_action(NO_REQUEST, response, 120, shared=True)
        private = decide_cache_action(NO_REQUEST, response, 120, shared=False)
        self.assertEqual(shared.action, STORE_FRESH)
        self.assertEqual(shared.freshness_lifetime, 300)
        self.assertEqual(private.action, REVALIDATE)
        self.assertEqual(private.freshness_lifetime, 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 30.
        age = current_age(
            age_header="10", date=995, request_time=998, response_time=1000, now=1030
        )
        self.assertEqual(age, 42)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(
            age_header=None, date=2000, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_no_store_precedence(self) -> None:
        response = parse_cache_control(
            "public, max-age=600, immutable, stale-while-revalidate=60, no-store"
        )
        decision = decide_cache_action(NO_REQUEST, response, 0, shared=True)
        self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_precedence(self) -> None:
        request = parse_cache_control("no-store, no-cache")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide_cache_action(request, response, 0, shared=False).action, BYPASS)

    def test_private_response_shared_vs_private_cache(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide_cache_action(NO_REQUEST, response, 10, shared=True).action, BYPASS)
        self.assertEqual(
            decide_cache_action(NO_REQUEST, response, 10, shared=False).action, STORE_FRESH
        )

    def test_no_cache_revalidates_even_when_fresh(self) -> None:
        response = parse_cache_control("max-age=600, no-cache")
        self.assertEqual(
            decide_cache_action(NO_REQUEST, response, 0, shared=False).action, REVALIDATE
        )
        request = parse_cache_control("no-cache")
        fresh = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide_cache_action(request, fresh, 0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        cases = {59: STORE_FRESH, 60: SERVE_STALE, 90: SERVE_STALE, 91: REVALIDATE}
        for age, expected in cases.items():
            with self.subTest(age=age):
                decision = decide_cache_action(NO_REQUEST, response, age, shared=False)
                self.assertEqual(decision.action, expected)

    def test_request_max_age_and_immutable(self) -> None:
        request = parse_cache_control("max-age=0")
        response = parse_cache_control("max-age=600")
        self.assertEqual(
            decide_cache_action(request, response, 5, shared=False).action, REVALIDATE
        )
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            decide_cache_action(request, immutable, 5, shared=False).action, STORE_FRESH
        )

    def test_decision_is_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide_cache_action(NO_REQUEST, response, 75, shared=True)
        second = decide_cache_action(NO_REQUEST, response, 75, shared=True)
        self.assertEqual(first, second)
        self.assertEqual((first.freshness_lifetime, first.current_age), (60, 75))


if __name__ == "__main__":
    unittest.main()
