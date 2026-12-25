import unittest

from repo_ready.http_cache_validator_d25o4_086 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "Immutable, Private, PUBLIC, Must-Revalidate, Proxy-Revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                private=True,
                public=True,
                immutable=True,
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="300", private="Set-Cookie, Authorization", no-cache="X-A\\"b"')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_multiple_header_lines(self) -> None:
        cc = parse_cache_control(["public", "max-age=10"])
        self.assertTrue(cc.public)
        self.assertEqual(cc.max_age, 10)

    def test_first_duplicate_wins_and_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, community=UCI, Max-Age=99")
        self.assertEqual(cc, CacheControl(max_age=10))

    def test_whitespace_around_equals_and_commas(self) -> None:
        cc = parse_cache_control("  max-age = 15 ,public ")
        self.assertEqual(cc.max_age, 15)
        self.assertTrue(cc.public)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedDirectives(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ["-1", "1.5", "abc", "", "+5", "1e3", "²", '"-3"', '""']:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_delta_directive_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("max-age, public")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_valid_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("007"), 7)
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide_cache_action("max-age=-1", age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1000, date=0), 0)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("s-maxage=1.5, max-age=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        decision = decide_cache_action("max-age=10, stale-while-revalidate=-5", age=12)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide_cache_action('=,,"unterminated, max-age==5, ;;;', age=3)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_negative_age_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide_cache_action("max-age=60", age=-1)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1300, date=1000), 5)


class TestCurrentAge(unittest.TestCase):
    def test_follows_rfc_9111_calculation(self) -> None:
        # apparent_age = 105 - 100 = 5; corrected_age_value = 10 + (105 - 103) = 12
        # corrected_initial_age = 12; resident_time = 130 - 105 = 25
        age = current_age(date=100, request_time=103, response_time=105, now=130, age_value=10)
        self.assertEqual(age, 37)

    def test_apparent_age_dominates_and_clock_skew_is_clamped(self) -> None:
        self.assertEqual(current_age(date=50, request_time=100, response_time=100, now=110), 60)
        self.assertEqual(current_age(date=200, request_time=100, response_time=100, now=110), 10)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide_cache_action("max-age=60", age=30)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_response_expires_at_its_lifetime(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", age=60).action, CacheAction.REVALIDATE)

    def test_s_maxage_override(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide_cache_action(header, age=120, shared=True).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide_cache_action(header, age=120, shared=False).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "public, max-age=3600, s-maxage=3600, immutable, stale-while-revalidate=60, NO-STORE"
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide_cache_action(header, age=0, shared=shared)
                self.assertEqual(decision.action, CacheAction.BYPASS)
                self.assertIn("no-store", decision.reason)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action("max-age=3600", "no-store", age=0)
        self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide_cache_action("private, max-age=60", age=0, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(
            decide_cache_action("private, max-age=60", age=0, shared=False).action, CacheAction.STORE_FRESH
        )

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide_cache_action("no-cache, max-age=600", age=0).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide_cache_action(header, age=60).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=89).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=90).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_for_shared_caches(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide_cache_action(header, age=110, shared=True).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=110, shared=False).action, CacheAction.REVALIDATE)

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide_cache_action(header, age=70).action, CacheAction.REVALIDATE)

    def test_proxy_revalidate_applies_to_shared_caches_only(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide_cache_action(header, age=70, shared=True).action, CacheAction.REVALIDATE)
        self.assertEqual(decide_cache_action(header, age=70, shared=False).action, CacheAction.SERVE_STALE)

    def test_request_directives_demand_fresher_response(self) -> None:
        self.assertEqual(decide_cache_action("max-age=600", "No-Cache", age=10).action, CacheAction.REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=600", "max-age=5", age=10).action, CacheAction.REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=600", "max-age=10", age=10).action, CacheAction.STORE_FRESH)
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, "max-age=0", age=70).action, CacheAction.REVALIDATE)

    def test_immutable_suppresses_client_revalidation_while_fresh(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide_cache_action(header, "no-cache", age=10).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide_cache_action(header, "no-cache", age=600).action, CacheAction.REVALIDATE)

    def test_missing_freshness_information_revalidates(self) -> None:
        self.assertEqual(decide_cache_action(None, age=0).action, CacheAction.REVALIDATE)
        decision = decide_cache_action("public", age=10, expires=1060, date=1000)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)

    def test_decisions_are_deterministic(self) -> None:
        header = "max-age=60, s-maxage=120, stale-while-revalidate=30"
        first = decide_cache_action(header, age=130, shared=True)
        self.assertEqual(first, decide_cache_action(header, age=130, shared=True))
        self.assertEqual(first.action.value, "serve_stale")


if __name__ == "__main__":
    unittest.main()
