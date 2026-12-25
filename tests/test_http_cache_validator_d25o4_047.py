import unittest

from repo_ready.http_cache_validator_d25o4_047 import (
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
        parsed = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "IMMUTABLE, Private, Public, Must-Revalidate, Proxy-Revalidate"
        )
        self.assertEqual(
            parsed,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie, X-Token", max-age="5"')
        self.assertTrue(parsed.private)
        self.assertEqual(parsed.max_age, 5)
        self.assertEqual(parsed.invalid, ())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, community=\"UCI\""), CacheControl())

    def test_large_values_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedDirectives(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_rejected(self) -> None:
        parsed = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(parsed.max_age)
        self.assertIsNone(parsed.s_maxage)
        self.assertIsNone(parsed.stale_while_revalidate)
        self.assertEqual(parsed.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds('"7"'), 7)
        for bad in (None, "", "-1", "+1", "1e3", "abc", "１２", '"', "1 2"):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))

    def test_garbage_header_does_not_crash(self) -> None:
        parsed = parse_cache_control('max-age="unterminated, ===, \\, no-store')
        self.assertIsNone(parsed.max_age)

    def test_invalid_max_age_is_stale(self) -> None:
        decision = decide_cache_action("max-age=abc", 0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_invalid_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self) -> None:
        self.assertEqual(decide_cache_action("s-maxage=-1, max-age=600", 10, shared=True).action, CacheAction.REVALIDATE)
        self.assertEqual(decide_cache_action("s-maxage=-1, max-age=600", 10).action, CacheAction.STORE_FRESH)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_expires_fallback(self) -> None:
        response = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(response, shared=True, date_value=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(response, shared=True, date_value=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(response, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date_value=95, age_value=3)
        # corrected_initial_age = max(102 - 95, 3 + 2) = 7; resident time = 48
        self.assertEqual(age, 55)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date_value=100, age_value=30)
        self.assertEqual(age, 30)

    def test_clock_skew_never_negative(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=90, date_value=200), 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action("max-age=60", 10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide_cache_action(header, 120, shared=True).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide_cache_action(header, 120, shared=False).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("max-age=600, no-store, immutable, stale-while-revalidate=60", None),
            ("max-age=600, no-cache", "no-store"),
            ("NO-STORE, max-age=600", "max-age=1000"),
        ):
            with self.subTest(response=response, request=request):
                decision = decide_cache_action(response, 0, request_cache_control=request, shared=True)
                self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide_cache_action("private, max-age=60", 0, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(decide_cache_action("private, max-age=60", 0).action, CacheAction.STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide_cache_action("no-cache, max-age=60", 0).action, CacheAction.REVALIDATE)
        decision = decide_cache_action("max-age=60", 0, request_cache_control="no-cache")
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(decide_cache_action(header, 10, request_cache_control="no-cache").action, CacheAction.STORE_FRESH)
        self.assertEqual(decide_cache_action(header, 70, request_cache_control="no-cache").action, CacheAction.REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        decision = decide_cache_action("max-age=600", 30, request_cache_control="max-age=10")
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, 59).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide_cache_action(header, 60).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide_cache_action(header, 90).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide_cache_action(header, 91).action, CacheAction.REVALIDATE)

    def test_must_revalidate_blocks_serve_stale(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=60, stale-while-revalidate=30, must-revalidate", 70).action,
            CacheAction.REVALIDATE,
        )
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide_cache_action(header, 70, shared=True).action, CacheAction.REVALIDATE)
        self.assertEqual(decide_cache_action(header, 70).action, CacheAction.SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("public, max-age=60, stale-while-revalidate=30", 75)
        self.assertEqual(decide_cache_action(*args, shared=True), decide_cache_action(*args, shared=True))


if __name__ == "__main__":
    unittest.main()
