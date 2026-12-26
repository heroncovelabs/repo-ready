import unittest

from repo_ready.http_cache_validator_d26o8b_035 import (
    BYPASS,
    DELTA_SECONDS_MAX,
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
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC, "
            "Must-Revalidate, Proxy-Revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                must_revalidate=True,
                proxy_revalidate=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_unknown_directives(self) -> None:
        cc = parse_cache_control(["public", "max-age=10, x-custom=\"a,b\""])
        self.assertEqual(cc, CacheControl(max_age=10, public=True))

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, Vary", private="X"')
        self.assertEqual(cc, CacheControl(max_age=30, no_cache=True, private=True))

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, DELTA_SECONDS_MAX)


class MalformedDirectiveTest(unittest.TestCase):
    def test_malformed_values_are_recorded_not_raised(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, public")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))
                self.assertTrue(cc.public)

    def test_missing_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds("-42"))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(cc), 0)
        self.assertEqual(decide(cc, age=0).action, REVALIDATE)

    def test_malformed_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, date=0, expires=600), 0)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        cc = parse_cache_control("s-maxage=1.5, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(now=100, request_time=100, response_time=100, age="-30")
        self.assertEqual(age, 0)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=60")
        request = parse_cache_control("max-age=abc")
        self.assertEqual(decide(response, request=request, age=1).action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(cc, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=120, shared=False).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), date=1000, expires=1300), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(CacheControl()), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_age_calculation(self) -> None:
        age = current_age(now=1100, request_time=990, response_time=1000, date=980, age="5")
        # apparent 20, corrected age 5 + 10 delay = 15, resident 100
        self.assertEqual(age, 120)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(now=1000, request_time=1000, response_time=1000, date=1000, age=50)
        self.assertEqual(age, 50)

    def test_clock_skew_does_not_go_negative(self) -> None:
        age = current_age(now=1000, request_time=1000, response_time=1000, date=2000)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "no-store, no-cache, max-age=600, stale-while-revalidate=60, public, immutable"
        )
        for shared in (False, True):
            with self.subTest(shared=shared):
                self.assertEqual(decide(cc, age=0, shared=shared).action, BYPASS)
                self.assertEqual(decide(cc, age=10_000, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            request=parse_cache_control("No-Store"),
            age=0,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_only_shared_caches(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=60"), age=0).action, REVALIDATE)
        decision = decide(
            parse_cache_control("max-age=60, immutable"),
            request=parse_cache_control("no-cache"),
            age=0,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(decide(response, request=request, age=20).action, STORE_FRESH)
        self.assertEqual(decide(response, request=request, age=40).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=59).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=60).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=89).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=60"), age=61).action, REVALIDATE)

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(cc, age=70).action, REVALIDATE)

    def test_shared_revalidation_directives_block_serving_stale(self) -> None:
        for header in (
            "max-age=60, stale-while-revalidate=30, proxy-revalidate",
            "s-maxage=60, stale-while-revalidate=30",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertEqual(decide(cc, age=70, shared=True).action, REVALIDATE)
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(cc, age=70, shared=False).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=70), decide(cc, age=70))


if __name__ == "__main__":
    unittest.main()
