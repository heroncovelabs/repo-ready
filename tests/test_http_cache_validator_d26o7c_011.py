import unittest

from repo_ready.http_cache_validator_d26o7c_011 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def action(response: str, age: float, *, shared: bool = False, request: str | None = None) -> CacheAction:
    return decide(response, current_age=age, shared=shared, request_cache_control=request).action


class TestParseCacheControl(unittest.TestCase):
    def test_empty_and_none_yield_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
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
                must_revalidate=True,
                proxy_revalidate=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_whitespace_and_quoted_arguments(self) -> None:
        cc = parse_cache_control('  max-age = "300" ,private="Set-Cookie, X-Foo", no-cache="a,b"')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)
        cc = parse_cache_control("max-age=abc, max-age=99")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo, bar=1, community=\"x\""), CacheControl())

    def test_huge_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedDirectives(unittest.TestCase):
    def test_parse_delta_seconds_rejects_malformed(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", "+5", "1e3", "²", '"-3"', "10 s"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds('"42"'), 42)

    def test_malformed_values_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=soon")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_argument_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age, s-maxage=").invalid, ("max-age", "s-maxage"))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="60, no-store')
        self.assertEqual(cc.invalid, ("max-age",))
        self.assertFalse(cc.no_store)

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-60")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1000, date=0), 0)
        self.assertEqual(action("max-age=-60", 0), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=1.5", 0), CacheAction.REVALIDATE)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        self.assertEqual(action("max-age=60, s-maxage=abc", 10, shared=True), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=60, s-maxage=abc", 10), CacheAction.STORE_FRESH)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        self.assertEqual(action("max-age=10, stale-while-revalidate=-30", 15), CacheAction.REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        self.assertEqual(action("max-age=60", 1, request="max-age=x"), CacheAction.REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=500, date=100), 60)

    def test_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=500, date=100), 400)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=50, date=100), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=500), 0)

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_and_response_delay(self) -> None:
        age = current_age(date=100, request_time=98, response_time=102, now=150)
        # apparent_age=2, corrected_age_value=0+4 -> initial 4, resident 48
        self.assertEqual(age, 52)

    def test_age_header_used_when_larger(self) -> None:
        age = current_age(date=100, request_time=99, response_time=100, now=110, age_header="30")
        self.assertEqual(age, 41)

    def test_date_in_future_is_clamped(self) -> None:
        age = current_age(date=200, request_time=100, response_time=100, now=105)
        self.assertEqual(age, 5)

    def test_malformed_age_header_ignored(self) -> None:
        for header in ("-10", "abc", "1.5", ""):
            with self.subTest(header=header):
                age = current_age(date=100, request_time=100, response_time=100, now=110, age_header=header)
                self.assertEqual(age, 10)


class TestDecide(unittest.TestCase):
    def test_fresh_and_stale(self) -> None:
        self.assertEqual(action("max-age=60", 59), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=60", 60), CacheAction.REVALIDATE)
        self.assertEqual(action("", 0), CacheAction.REVALIDATE)

    def test_decision_reports_lifetime_and_age(self) -> None:
        decision = decide("max-age=60, s-maxage=300", current_age=100, shared=True)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 300)
        self.assertEqual(decision.current_age, 100)
        self.assertEqual(decision.action.value, "store_fresh")

    def test_s_maxage_override(self) -> None:
        self.assertEqual(action("max-age=60, s-maxage=300", 100, shared=True), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=60, s-maxage=300", 100), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600, s-maxage=30", 100, shared=True), CacheAction.REVALIDATE)

    def test_expires_used_without_cache_control(self) -> None:
        decision = decide(None, current_age=10, shared=False, expires=200, date=100)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)

    def test_no_store_takes_precedence(self) -> None:
        for response in (
            "no-store, max-age=600",
            "max-age=600, immutable, no-store",
            "NO-STORE, stale-while-revalidate=600",
            "no-store, no-cache, public",
        ):
            with self.subTest(response=response):
                self.assertEqual(action(response, 0), CacheAction.BYPASS)
                self.assertEqual(action(response, 0, shared=True), CacheAction.BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(action("max-age=600, immutable", 0, request="No-Store"), CacheAction.BYPASS)

    def test_private_bypasses_only_shared_caches(self) -> None:
        self.assertEqual(action("private, max-age=60", 10, shared=True), CacheAction.BYPASS)
        self.assertEqual(action("private, max-age=60", 10), CacheAction.STORE_FRESH)
        self.assertEqual(action("public, max-age=60", 10, shared=True), CacheAction.STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        self.assertEqual(action("no-cache, max-age=600", 0), CacheAction.REVALIDATE)
        self.assertEqual(action("no-cache, max-age=600, immutable", 0), CacheAction.REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(action("max-age=600", 10, request="no-cache"), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", 10, request="max-age=5"), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", 10, request="max-age=10"), CacheAction.STORE_FRESH)

    def test_immutable_ignores_reload_while_fresh(self) -> None:
        self.assertEqual(action("max-age=600, immutable", 10, request="no-cache"), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=600, immutable", 10, request="max-age=0"), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=600, immutable", 600, request="no-cache"), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(response, 30), CacheAction.STORE_FRESH)
        self.assertEqual(action(response, 60), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, 89), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, 90), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        self.assertEqual(
            action("max-age=60, stale-while-revalidate=30, must-revalidate", 70), CacheAction.REVALIDATE
        )

    def test_proxy_revalidate_and_s_maxage_block_stale_only_for_shared(self) -> None:
        for response in (
            "max-age=60, stale-while-revalidate=30, proxy-revalidate",
            "max-age=60, s-maxage=60, stale-while-revalidate=30",
        ):
            with self.subTest(response=response):
                self.assertEqual(action(response, 70, shared=True), CacheAction.REVALIDATE)
                self.assertEqual(action(response, 70), CacheAction.SERVE_STALE)

    def test_request_no_cache_overrides_stale_while_revalidate(self) -> None:
        self.assertEqual(
            action("max-age=60, stale-while-revalidate=30", 70, request="no-cache"), CacheAction.REVALIDATE
        )

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        first = decide(*args, current_age=70, shared=True)
        self.assertEqual([decide(*args, current_age=70, shared=True) for _ in range(3)], [first] * 3)


if __name__ == "__main__":
    unittest.main()
