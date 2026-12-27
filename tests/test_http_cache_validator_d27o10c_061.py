import unittest

from repo_ready.http_cache_validator_d27o10c_061 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="300", no-cache="Set-Cookie, Vary", private="X-Foo"')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, foo=bar"), CacheControl())

    def test_huge_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", "+3", "١٢", '"-1"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_age_directive_without_value(self) -> None:
        cc = parse_cache_control("stale-while-revalidate, max-age")
        self.assertEqual(cc.malformed, ("stale-while-revalidate", "max-age"))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertIsNone(cc.max_age)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-1"))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 0)
        self.assertEqual(evaluate(cc, current_age=0, shared=False).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_never_serves_stale(self) -> None:
        decision = evaluate("max-age=10, stale-while-revalidate=1.5", current_age=11, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=1000, response_time=1002, now=1100, date=995, age=3)
        # apparent_age=7, corrected_age_value=3+2=5, resident_time=98
        self.assertEqual(age, 105)

    def test_without_date(self) -> None:
        self.assertEqual(current_age(request_time=10, response_time=10, now=25), 15)

    def test_rejects_invalid_times(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=-1, response_time=0, now=0)
        with self.assertRaises(TypeError):
            current_age(request_time="0", response_time=0, now=0)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = evaluate("max-age=60", current_age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(evaluate("max-age=60", current_age=60, shared=False).action, REVALIDATE)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(header, current_age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(evaluate(header, current_age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, stale-while-revalidate=60", None),
            ("max-age=600, public", "No-Store"),
            ("no-cache, no-store", None),
        ):
            with self.subTest(response=response, request=request):
                decision = evaluate(response, request, current_age=0, shared=True)
                self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(evaluate("private, max-age=60", current_age=0, shared=True).action, BYPASS)
        self.assertEqual(evaluate("private, max-age=60", current_age=0, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, current_age=70, shared=False).action, SERVE_STALE)
        self.assertEqual(evaluate(header, current_age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(evaluate(header, current_age=91, shared=False).action, REVALIDATE)

    def test_request_no_cache_blocks_stale_while_revalidate(self) -> None:
        decision = evaluate("max-age=60, stale-while-revalidate=30", "no-cache", current_age=70, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_response_no_cache_always_revalidates(self) -> None:
        self.assertEqual(evaluate("no-cache, max-age=600", current_age=0, shared=False).action, REVALIDATE)

    def test_request_directives(self) -> None:
        self.assertEqual(evaluate("max-age=600", "no-cache", current_age=5, shared=False).action, REVALIDATE)
        self.assertEqual(evaluate("max-age=600", "max-age=10", current_age=20, shared=False).action, REVALIDATE)
        self.assertEqual(evaluate("max-age=600", "max-age=10", current_age=5, shared=False).action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        self.assertEqual(evaluate("max-age=600", "max-age=-1", current_age=5, shared=False).action, STORE_FRESH)

    def test_immutable_skips_revalidation_while_fresh(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(evaluate(header, "no-cache", current_age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(evaluate(header, "no-cache", current_age=600, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        request = parse_cache_control("max-age=100")
        first = evaluate("s-maxage=50, stale-while-revalidate=10", request, current_age=55, shared=True)
        second = evaluate("s-maxage=50, stale-while-revalidate=10", request, current_age=55, shared=True)
        self.assertEqual(first, second)
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
