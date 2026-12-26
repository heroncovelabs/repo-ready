import unittest

from repo_ready.http_cache_validator_d26o8a_099 import (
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
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, no-STORE, Stale-While-Revalidate=30, Immutable, Private"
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, Vary", private')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=+5", "max-age=٣"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_conflicting_duplicates_are_invalid(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=10, MAX-AGE=10").max_age, 10)

    def test_invalid_freshness_makes_response_stale(self) -> None:
        cc = parse_cache_control("s-maxage=-5, max-age=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide("s-maxage=-5, max-age=600", 1).action, REVALIDATE)

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=oops", 15)
        self.assertEqual(decision.action, REVALIDATE)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide('=,,"unterminated, max-age==, ;;', 0, request_header="max-age=-3")
        self.assertEqual(decision.action, REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds("1e3"))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(decide("max-age=60, s-maxage=300", 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide("max-age=60, s-maxage=300", 120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public")), 0)

    def test_current_age(self) -> None:
        age = current_age(date_value=100, request_time=98, response_time=102, now=110, age_value=5)
        # corrected_initial_age = max(apparent 2, age 5 + delay 4) = 9; resident 8.
        self.assertEqual(age, 17)

    def test_current_age_clock_skew_and_missing_age(self) -> None:
        age = current_age(date_value=200, request_time=100, response_time=100, now=130, age_value=None)
        self.assertEqual(age, 30)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", 10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, stale-while-revalidate=60", None),
            ("max-age=600, public", "no-store"),
            ("no-cache, NO-STORE", None),
        ):
            with self.subTest(response=response, request=request):
                self.assertEqual(decide(response, 0, request_header=request, shared=True).action, BYPASS)
                self.assertEqual(decide(response, 0, request_header=request).action, BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(decide("private, max-age=60", 1, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", 1, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", 1).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", 1, request_header="no-cache").action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", 30, request_header="max-age=10").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", 5, request_header="max-age=10").action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        self.assertEqual(decide("max-age=600, immutable", 1, request_header="no-cache").action, STORE_FRESH)
        self.assertEqual(decide("max-age=600, immutable", 700, request_header="no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, 59).action, STORE_FRESH)
        self.assertEqual(decide(header, 60).action, SERVE_STALE)
        self.assertEqual(decide(header, 90).action, SERVE_STALE)
        self.assertEqual(decide(header, 91).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, 110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, 110, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", 75)
        self.assertEqual(decide(*args), decide(*args))


if __name__ == "__main__":
    unittest.main()
