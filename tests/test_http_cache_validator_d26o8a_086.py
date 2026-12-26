import unittest

from repo_ready.http_cache_validator_d26o8a_086 import (
    BYPASS,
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
    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, Stale-While-Revalidate=30, "
            "No-Cache, NO-STORE, Immutable, Must-Revalidate, Proxy-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.public)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)
        self.assertEqual(cc.invalid, frozenset())

    def test_private_with_quoted_field_list(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="10"').max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_and_whitespace_ignored(self) -> None:
        cc = parse_cache_control(" , foo=bar,, max-age = 7 ,")
        self.assertEqual(cc.max_age, 7)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_seconds_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "²", "+5", None):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=soon, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
        )
        self.assertTrue(cc.no_store)

    def test_missing_argument_is_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, frozenset({"max-age"}))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.invalid)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=100, date=0), 0)
        self.assertEqual(decide(cc, 0, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_age_header_is_ignored(self) -> None:
        age = current_age(request_time=0, response_time=0, now=5, age_header="-3")
        self.assertEqual(age, 5)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(cc, 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, 120, shared=False).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1010, date=995, age_header="3"
        )
        # apparent 7, corrected age value 3 + 2 = 5, resident 8.
        self.assertEqual(age, 15)

    def test_age_header_list_uses_first_member(self) -> None:
        age = current_age(request_time=0, response_time=0, now=0, age_header="4, 9")
        self.assertEqual(age, 4)


class DecideTest(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("public, max-age=600, immutable, no-store")
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(cc, 0, shared=shared)
                self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        cc = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(cc, 0, shared=False, request=request).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, 10, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, 10, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        cc = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(cc, 0, shared=False).action, REVALIDATE)

    def test_fresh_and_stale_boundary(self) -> None:
        cc = parse_cache_control("max-age=60")
        decision = decide(cc, 59, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)
        self.assertEqual(decide(cc, 60, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 30, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, 75, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, 75, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(cc, 90, shared=False).action, REVALIDATE)

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(cc, 75, shared=False).action, REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_for_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=60, max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 75, shared=True).action, REVALIDATE)
        self.assertEqual(decide(cc, 75, shared=False).action, SERVE_STALE)

    def test_request_directives_force_revalidation(self) -> None:
        cc = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("No-Cache")
        max_age = parse_cache_control("max-age=10")
        self.assertEqual(decide(cc, 5, shared=False, request=no_cache).action, REVALIDATE)
        self.assertEqual(decide(cc, 20, shared=False, request=max_age).action, REVALIDATE)
        self.assertEqual(decide(cc, 5, shared=False, request=max_age).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_reload(self) -> None:
        cc = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(cc, 5, shared=False, request=request).action, STORE_FRESH)
        self.assertEqual(decide(cc, 700, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 70, shared=True), decide(cc, 70, shared=True))


if __name__ == "__main__":
    unittest.main()
