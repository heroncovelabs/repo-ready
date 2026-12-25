import unittest

from repo_ready.http_cache_validator_d25o6a_023 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, Must-Revalidate"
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
                must_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_header_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.invalid, ())

    def test_whitespace_around_equals(self) -> None:
        self.assertEqual(parse_cache_control("max-age = 5").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_huge_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+5", "1_000", "²", '"-3"'):
            with self.subTest(value=value):
                cc = parse_cache_control(
                    f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}"
                )
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(
                    cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
                )

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, no-store")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))
        self.assertTrue(cc.no_store)

    def test_garbage_does_not_crash(self) -> None:
        for header in ('=, ==, "unterminated', 'max-age="5', "\\", ",,,=,"):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide_cache_action(cc, 0, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=1.5")
        self.assertEqual(decide_cache_action(cc, 12).action, REVALIDATE)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-5"))
        self.assertIsNone(parse_age("3.2"))
        self.assertIsNone(parse_age("soon"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_action(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide_cache_action(cc, 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(cc, 120, shared=False).action, REVALIDATE)

    def test_s_maxage_alone_is_ignored_by_private_caches(self) -> None:
        cc = parse_cache_control("s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_expires_minus_date_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, expires=1_100.0, date=1_000.0), 100
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=True, expires=900.0, date=1_000.0), 0
        )
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, expires=1_100.0, date=1_000.0), 5
        )


class TestCurrentAge(unittest.TestCase):
    def test_uses_corrected_age_value(self) -> None:
        age = current_age(
            age_value=30,
            date_value=1_000.0,
            request_time=1_000.0,
            response_time=1_002.0,
            now=1_010.0,
        )
        # corrected_initial_age = max(2, 30 + 2) = 32; resident_time = 8.
        self.assertEqual(age, 40)

    def test_uses_apparent_age_when_larger(self) -> None:
        age = current_age(
            age_value=None,
            date_value=900.0,
            request_time=1_000.0,
            response_time=1_001.0,
            now=1_001.0,
        )
        self.assertEqual(age, 101)

    def test_clock_skew_never_goes_negative(self) -> None:
        age = current_age(
            age_value=None,
            date_value=2_000.0,
            request_time=1_000.0,
            response_time=1_000.0,
            now=1_000.0,
        )
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action(parse_cache_control("max-age=60"), 10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide_cache_action(cc, 60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "no-store, no-cache, max-age=600, immutable, stale-while-revalidate=60"
        )
        self.assertEqual(decide_cache_action(cc, 0).action, BYPASS)
        self.assertEqual(decide_cache_action(cc, 0, shared=False).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("No-Store")
        cc = parse_cache_control("max-age=600")
        self.assertEqual(decide_cache_action(cc, 0, request=request).action, BYPASS)

    def test_private_response_shared_vs_private_cache(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide_cache_action(cc, 0, shared=True).action, BYPASS)
        self.assertEqual(decide_cache_action(cc, 0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide_cache_action(cc, 0).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        cc = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("no-cache")
        max_age = parse_cache_control("max-age=5")
        cases = [
            (1, no_cache, REVALIDATE),
            (10, max_age, REVALIDATE),
            (5, max_age, STORE_FRESH),
        ]
        for age, request, expected in cases:
            with self.subTest(age=age, request=request):
                action = decide_cache_action(cc, age, request=request).action
                self.assertEqual(action, expected)

    def test_fresh_immutable_ignores_request_revalidation(self) -> None:
        cc = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        fresh = decide_cache_action(cc, 10, request=request)
        stale = decide_cache_action(cc, 600, request=request)
        self.assertEqual(fresh.action, STORE_FRESH)
        self.assertEqual(stale.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(cc, 59).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(cc, 60).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(cc, 89).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(cc, 90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(cc, 70, shared=True).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(cc, 70, shared=False).action, REVALIDATE)

    def test_must_revalidate_disables_serving_stale(self) -> None:
        cc = parse_cache_control(
            "max-age=60, stale-while-revalidate=30, must-revalidate"
        )
        self.assertEqual(decide_cache_action(cc, 70).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(cc, 70), decide_cache_action(cc, 70))


if __name__ == "__main__":
    unittest.main()
