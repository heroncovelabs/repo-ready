import unittest

from repo_ready.http_cache_validator_d25o1_030 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


class ParseCacheControlTestCase(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, frozenset())

    def test_empty_and_missing_headers(self) -> None:
        for header in (None, "", " , ,"):
            cc = parse_cache_control(header)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "١٢", "+5"):
            cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
            self.assertIsNone(cc.max_age, value)
            self.assertIsNone(cc.s_maxage, value)
            self.assertEqual(cc.invalid, {"max-age", "s-maxage"}, value)
        cc = parse_cache_control("stale-while-revalidate")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, {"stale-while-revalidate"})


class FreshnessLifetimeTestCase(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_malformed_lifetime_is_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTestCase(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1010,
            date_value=995,
            age_header="3",
        )
        # apparent_age=7, corrected_age_value=3+2=5, initial=7, resident=8
        self.assertEqual(age, 15)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(request_time=0, response_time=1, now=4, age_header="100")
        self.assertEqual(age, 104)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-5", "1.5", "soon", ""):
            age = current_age(
                request_time=0, response_time=0, now=10, age_header=header
            )
            self.assertEqual(age, 10, header)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(request_time=10, response_time=10, now=10, date_value=50)
        self.assertEqual(age, 0)


class DecideCacheActionTestCase(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide_cache_action("max-age=60", 30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", 60).action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide_cache_action(header, 50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, 50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=600",
            "max-age=600, stale-while-revalidate=60, NO-STORE",
            "no-cache, no-store",
            "immutable, no-store, max-age=600",
        ):
            for shared in (True, False):
                decision = decide_cache_action(header, 0, shared=shared)
                self.assertEqual(decision.action, BYPASS, header)
        decision = decide_cache_action("max-age=600", 0, request_header="no-store")
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_cache_action(header, 10, shared=True).action, BYPASS)
        self.assertEqual(decide_cache_action(header, 10, shared=False).action, STORE_FRESH)
        public = "public, max-age=60"
        self.assertEqual(decide_cache_action(public, 10, shared=True).action, STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        decision = decide_cache_action("no-cache, max-age=600, immutable", 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, 59).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, 60).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, 90).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, 91).action, REVALIDATE)

    def test_stale_while_revalidate_respects_request_no_cache(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        decision = decide_cache_action(header, 70, request_header="no-cache")
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_directives_force_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", 10, request_header="No-Cache").action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", 10, request_header="max-age=5").action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", 10, request_header="max-age=20").action,
            STORE_FRESH,
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        decision = decide_cache_action(header, 10, request_header="no-cache")
        self.assertEqual(decision.action, STORE_FRESH)
        decision = decide_cache_action(header, 600, request_header="no-cache")
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_headers_do_not_crash(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc, stale-while-revalidate=xyz",
            's-maxage="", max-age=',
            '=,,=, "unterminated',
            "\x00garbage;;;",
        ):
            for shared in (True, False):
                decision = decide_cache_action(
                    header, 0, request_header="max-age=-3", shared=shared
                )
                self.assertEqual(decision.action, REVALIDATE, header)
                self.assertEqual(decision.freshness_lifetime, 0, header)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        header = "max-age=600, s-maxage=-10"
        self.assertEqual(decide_cache_action(header, 1, shared=True).action, REVALIDATE)
        self.assertEqual(decide_cache_action(header, 1, shared=False).action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
