import unittest

from repo_ready.http_cache_validator_d26o7a_199 import (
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


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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

    def test_none_and_empty_headers_have_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, max-age=1").max_age, 1)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_age_values_are_recorded_not_raised(self) -> None:
        for value in ("-1", "1.5", "abc", "", "١٢", "10s"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-5")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "42" '), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("+3"))

    def test_malformed_max_age_is_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(CacheControl(), response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=abc")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=oops")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=10, shared=False).action, STORE_FRESH)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(CacheControl(), response, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(CacheControl(), response, age=120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(date=100, request_time=98, response_time=102, now=110, age_value=3)
        # corrected_age_value = 3 + 4 = 7 > apparent_age 2; resident time 8.
        self.assertEqual(age, 15)

    def test_apparent_age_never_negative(self) -> None:
        age = current_age(date=200, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 0)

    def test_rejects_invalid_times(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=0, response_time=0, now=0, age_value=-1)
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=5, response_time=1, now=6)
        with self.assertRaises(TypeError):
            current_age(date="0", request_time=0, response_time=0, now=0)  # type: ignore[arg-type]


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("max-age=60, no-cache, stale-while-revalidate=30, no-store")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, BYPASS)
        request = parse_cache_control("no-store")
        fresh = parse_cache_control("max-age=60, immutable")
        self.assertEqual(decide(request, fresh, age=0, shared=True).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=60, immutable")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_fresh_immutable(self) -> None:
        request = parse_cache_control("no-cache")
        plain = parse_cache_control("max-age=60")
        immutable = parse_cache_control("max-age=60, immutable")
        self.assertEqual(decide(request, plain, age=10, shared=False).action, REVALIDATE)
        self.assertEqual(decide(request, immutable, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(request, immutable, age=90, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_fresh_response(self) -> None:
        request = parse_cache_control("max-age=5")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=10, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(CacheControl(), response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(CacheControl(), response, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(CacheControl(), response, age=91, shared=False).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(CacheControl(), response, age=61, shared=False).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        response = parse_cache_control("s-maxage=10, stale-while-revalidate=5")
        first = decide(CacheControl(), response, age=12, shared=True)
        self.assertEqual(first, decide(CacheControl(), response, age=12, shared=True))
        self.assertEqual(first.action, SERVE_STALE)

    def test_rejects_negative_age(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), CacheControl(), age=-1, shared=False)


if __name__ == "__main__":
    unittest.main()
