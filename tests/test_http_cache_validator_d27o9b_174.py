import unittest

from repo_ready.http_cache_validator_d27o9b_174 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_whitespace(self) -> None:
        cc = parse_cache_control('max-age = "45" ,private="Set-Cookie, X-Token"')
        self.assertEqual(cc.max_age, 45)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, x-ext=foo, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=1e3"):
            with self.subTest(value=value):
                cc = parse_cache_control(value)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, frozenset({"max-age"}))

    def test_malformed_values_for_each_age_directive(self) -> None:
        cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=soon, max-age=7")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.invalid, frozenset({"s-maxage", "stale-while-revalidate"}))

    def test_garbage_header_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "===,,,", "\x00\xff", 'no-cache="'):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)


class TestParseDeltaSeconds(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 30 "), 30)
        self.assertEqual(parse_delta_seconds('"30"'), 30)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("+3"))
        self.assertIsNone(parse_delta_seconds("-3"))

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 30), MAX_DELTA_SECONDS)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True, date=1000, expires=5000), 60)

    def test_expires_minus_date_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=500), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_freshness_directive_means_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=-1"), shared=False), 0)
        cc = parse_cache_control("s-maxage=1.5, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(date=100, request_time=98, response_time=102, now=150, age="10")
        # corrected_initial_age = max(2, 10 + 4) = 14; resident_time = 48
        self.assertEqual(age, 62)

    def test_apparent_age_dominates_and_clock_skew_is_clamped(self) -> None:
        self.assertEqual(current_age(date=50, request_time=100, response_time=100, now=110), 60)
        self.assertEqual(current_age(date=200, request_time=100, response_time=100, now=110), 10)

    def test_malformed_age_header_is_ignored(self) -> None:
        for raw in ("-5", "abc", "2.5", ""):
            with self.subTest(raw=raw):
                self.assertEqual(
                    current_age(date=100, request_time=100, response_time=100, now=130, age=raw),
                    30,
                )


class TestEvaluate(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = evaluate(parse_cache_control("max-age=60"), shared=True, current_age=10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_decision_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(evaluate(cc, shared=True, current_age=30).action, CacheAction.REVALIDATE)
        self.assertEqual(evaluate(cc, shared=False, current_age=30).action, CacheAction.STORE_FRESH)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("no-store, max-age=600, immutable, stale-while-revalidate=60, public")
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(evaluate(cc, shared=shared, current_age=0).action, CacheAction.BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = evaluate(
            parse_cache_control("max-age=600"),
            request=parse_cache_control("No-Store"),
            shared=False,
            current_age=0,
        )
        self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(evaluate(cc, shared=True, current_age=0).action, CacheAction.BYPASS)
        self.assertEqual(evaluate(cc, shared=False, current_age=0).action, CacheAction.STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600, immutable")
        self.assertEqual(evaluate(cc, shared=False, current_age=0).action, CacheAction.REVALIDATE)

    def test_request_no_cache_and_max_age_force_revalidation(self) -> None:
        cc = parse_cache_control("max-age=600")
        for request in ("no-cache", "max-age=0"):
            with self.subTest(request=request):
                decision = evaluate(
                    cc, request=parse_cache_control(request), shared=False, current_age=5
                )
                self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        cc = parse_cache_control("max-age=600, immutable")
        decision = evaluate(cc, request=parse_cache_control("no-cache"), shared=False, current_age=5)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(evaluate(cc, shared=True, current_age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate(cc, shared=True, current_age=60).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(cc, shared=True, current_age=90).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(cc, shared=True, current_age=91).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_not_used_when_request_demands_revalidation(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        decision = evaluate(cc, request=parse_cache_control("no-cache"), shared=True, current_age=70)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_headers_lead_to_safe_revalidation(self) -> None:
        for header in ("max-age=-60", "max-age=sixty", "s-maxage=3.5, max-age=60"):
            with self.subTest(header=header):
                decision = evaluate(parse_cache_control(header), shared=True, current_age=1)
                self.assertEqual(decision.action, CacheAction.REVALIDATE)
                self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_is_not_used(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=-30")
        self.assertEqual(evaluate(cc, shared=True, current_age=70).action, CacheAction.REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = evaluate(cc, shared=True, current_age=75)
        self.assertEqual(first, evaluate(cc, shared=True, current_age=75))
        self.assertEqual(first.action.value, "serve_stale")


if __name__ == "__main__":
    unittest.main()
