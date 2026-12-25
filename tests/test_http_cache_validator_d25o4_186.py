import unittest

from repo_ready.http_cache_validator_d25o4_186 import (
    ACTIONS,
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


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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

    def test_quoted_values_and_extensions(self) -> None:
        cc = parse_cache_control('max-age="300", private="Set-Cookie, X-Id", must-revalidate')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.private)
        self.assertEqual(cc.extensions, {"must-revalidate": None})

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "+5", "", '"-3"', "1e3"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-5, public")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.public)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-60", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide('max-age=="x, ="unterminated', "max-age=oops", age=5, shared=True)
        self.assertIn(decision.action, ACTIONS)


class FreshnessTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False).action, REVALIDATE)

    def test_no_lifetime_without_age_directives(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        age = current_age(date_value=100, request_time=98, response_time=104, now=130, age_value=2)
        # apparent 4, corrected age value 2 + 6 = 8, resident 26
        self.assertEqual(age, 34)

    def test_current_age_ignores_clock_skew(self) -> None:
        self.assertEqual(current_age(date_value=200, request_time=100, response_time=100, now=110), 10)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide("max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, s-maxage=600, stale-while-revalidate=60, immutable, no-cache, no-store"
        self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(header, age=0, shared=False).action, BYPASS)
        self.assertEqual(decide("max-age=600", "NO-STORE", age=0, shared=False).action, BYPASS)

    def test_private_is_bypassed_only_by_shared_caches(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("max-age=60, no-cache", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "no-cache", age=0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, age=110, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=30", age=60, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=90", age=60, shared=False).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_max_age(self) -> None:
        decision = decide("max-age=600, immutable", "max-age=0", age=60, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        stale = decide("max-age=30, immutable", "max-age=0", age=60, shared=False)
        self.assertEqual(stale.action, REVALIDATE)

    def test_accepts_parsed_directives(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, CacheControl(), age=1, shared=True).action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", age=70, shared=True)
        second = decide("max-age=60, stale-while-revalidate=30", age=70, shared=True)
        self.assertEqual(first, second)

    def test_negative_age_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1, shared=False)


if __name__ == "__main__":
    unittest.main()
