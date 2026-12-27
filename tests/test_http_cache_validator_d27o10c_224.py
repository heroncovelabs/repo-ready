import unittest

from repo_ready.http_cache_validator_d27o10c_224 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def action(
    response_header: str | None,
    *,
    age: float,
    shared: bool = False,
    request_header: str | None = None,
) -> CacheAction:
    """Evaluate a response received instantly at t=0 and looked up at t=age."""
    return evaluate_cache(
        response_header,
        shared=shared,
        request_time=0,
        response_time=0,
        now=age,
        request_header=request_header,
    ).action


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_supported_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=60, s-maxage=120, stale-while-revalidate=30, immutable, "
            "must-revalidate, proxy-revalidate, no-cache, no-store, private"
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

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, IMMUTABLE, Private")
        self.assertEqual((cc.max_age, cc.s_maxage), (10, 20))
        self.assertTrue(cc.no_store and cc.immutable and cc.private)

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_qualified_field_lists_respect_quoted_commas(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token", private="Authorization", max-age=5')
        self.assertTrue(cc.no_cache and cc.private)
        self.assertEqual(cc.no_cache_fields, ("set-cookie", "x-token"))
        self.assertEqual(cc.private_fields, ("authorization",))
        self.assertEqual(cc.max_age, 5)

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="5"').max_age, 5)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz").max_age, None)


class TestMalformedDirectives(unittest.TestCase):
    def test_parse_delta_seconds(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", "1e3", "+5", "²"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 0 "), 0)
        self.assertEqual(parse_delta_seconds("9" * 30), MAX_DELTA_SECONDS)

    def test_malformed_values_are_recorded_not_coerced(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate")
        self.assertEqual((cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (None, None, None))
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_is_stale_even_with_expires(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=3600), 0)
        self.assertIs(action("max-age=abc", age=0), CacheAction.REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        self.assertIs(action("max-age=60, s-maxage=-5", age=10, shared=True), CacheAction.REVALIDATE)
        self.assertIs(action("max-age=60, s-maxage=-5", age=10), CacheAction.STORE_FRESH)

    def test_malformed_stale_while_revalidate_gives_no_stale_window(self) -> None:
        self.assertIs(action("max-age=10, stale-while-revalidate=x", age=15), CacheAction.REVALIDATE)

    def test_malformed_request_max_age_is_conservative(self) -> None:
        self.assertIs(
            action("max-age=60", age=10, request_header="max-age=-3"), CacheAction.REVALIDATE
        )

    def test_garbage_headers_do_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,=,=", "max-age==", "\x00\xff"):
            with self.subTest(header=header):
                self.assertIsInstance(action(header, age=0), CacheAction)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=5, age="-7"), 5)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=3600), 60)

    def test_expires_fallback_and_no_heuristics(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        # apparent_age = 102 - 90 = 12; corrected_age_value = 5 + 2 = 7.
        self.assertEqual(
            current_age(request_time=100, response_time=102, now=150, date=90, age="5"), 60
        )
        # Age header dominates when larger than the apparent age.
        self.assertEqual(
            current_age(request_time=100, response_time=102, now=150, date=100, age="30"), 80
        )

    def test_date_in_future_does_not_produce_negative_age(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=0, date=500), 0)


class TestEvaluateCache(unittest.TestCase):
    def test_fresh_then_stale(self) -> None:
        self.assertIs(action("max-age=60", age=59), CacheAction.STORE_FRESH)
        self.assertIs(action("max-age=60", age=60), CacheAction.REVALIDATE)

    def test_s_maxage_override_in_decision(self) -> None:
        self.assertIs(action("max-age=10, s-maxage=100", age=50, shared=True), CacheAction.STORE_FRESH)
        self.assertIs(action("max-age=10, s-maxage=100", age=50), CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, stale-while-revalidate=600, public"
        self.assertIs(action(header, age=0), CacheAction.BYPASS)
        self.assertIs(action(header, age=0, shared=True), CacheAction.BYPASS)
        self.assertIs(action("max-age=600", age=0, request_header="NO-STORE"), CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertIs(action("private, max-age=60", age=0, shared=True), CacheAction.BYPASS)
        self.assertIs(action("private, max-age=60", age=0), CacheAction.STORE_FRESH)
        self.assertIs(
            action('private="Set-Cookie", max-age=60', age=0, shared=True), CacheAction.STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertIs(action("no-cache, max-age=600", age=0), CacheAction.REVALIDATE)
        self.assertIs(action("max-age=600", age=0, request_header="no-cache"), CacheAction.REVALIDATE)
        self.assertIs(action('no-cache="Set-Cookie", max-age=600', age=0), CacheAction.STORE_FRESH)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertIs(action("max-age=600", age=30, request_header="max-age=10"), CacheAction.REVALIDATE)
        self.assertIs(action("max-age=600", age=5, request_header="max-age=10"), CacheAction.STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        header = "max-age=600, immutable"
        self.assertIs(action(header, age=10, request_header="no-cache"), CacheAction.STORE_FRESH)
        self.assertIs(action(header, age=700, request_header="no-cache"), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertIs(action(header, age=30), CacheAction.STORE_FRESH)
        self.assertIs(action(header, age=75), CacheAction.SERVE_STALE)
        self.assertIs(action(header, age=75, shared=True), CacheAction.SERVE_STALE)
        self.assertIs(action(header, age=90), CacheAction.REVALIDATE)

    def test_revalidation_directives_forbid_serving_stale(self) -> None:
        swr = "max-age=60, stale-while-revalidate=30"
        self.assertIs(action(f"{swr}, must-revalidate", age=75), CacheAction.REVALIDATE)
        self.assertIs(action(f"{swr}, proxy-revalidate", age=75, shared=True), CacheAction.REVALIDATE)
        self.assertIs(action(f"{swr}, proxy-revalidate", age=75), CacheAction.SERVE_STALE)
        # s-maxage carries proxy-revalidate semantics for shared caches.
        self.assertIs(action(f"{swr}, s-maxage=60", age=75, shared=True), CacheAction.REVALIDATE)

    def test_decision_reports_lifetime_and_age(self) -> None:
        decision = evaluate_cache(
            "max-age=60", shared=False, request_time=0, response_time=1, now=11, age="4"
        )
        self.assertEqual(
            (decision.action, decision.freshness_lifetime, decision.current_age),
            (CacheAction.STORE_FRESH, 60, 15),
        )
        self.assertEqual(decision.reason, "fresh")


if __name__ == "__main__":
    unittest.main()
