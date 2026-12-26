import unittest

from repo_ready.http_cache_validator_d26o8b_186 import (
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
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_quoted_arguments_keep_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, must-understand"), CacheControl())

    def test_malformed_delta_directives_are_recorded(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid,
            frozenset({"max-age", "s-maxage", "stale-while-revalidate"}),
        )

    def test_missing_delta_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, frozenset({"max-age"}))
        self.assertEqual(parse_cache_control("max-age=").invalid, frozenset({"max-age"}))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds("9" * 20), MAX_DELTA_SECONDS)
        for bad in (None, "", "-5", "+5", "1e3", "3.0", "١٢", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1300, date=1000), 60)

    def test_expires_minus_date_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_applicable_directive_means_stale(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1300, date=1000), 0)
        cc = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            age_header="10",
            date_value=1000,
            request_time=1001,
            response_time=1003,
            now=1053,
        )
        # corrected_initial_age = max(3, 10 + 2) = 12; resident_time = 50.
        self.assertEqual(age, 62)

    def test_apparent_age_used_when_larger(self) -> None:
        age = current_age(
            age_header=None, date_value=900, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)

    def test_invalid_or_list_age_header(self) -> None:
        kwargs = dict(date_value=1000, request_time=1000, response_time=1000, now=1005)
        self.assertEqual(current_age(age_header="-7", **kwargs), 5)
        self.assertEqual(current_age(age_header="abc", **kwargs), 5)
        self.assertEqual(current_age(age_header="20, 99", **kwargs), 25)


class TestEvaluate(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = evaluate("max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(evaluate("max-age=60", shared=False, age=60).action, CacheAction.REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(header, shared=True, age=50).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate(header, shared=False, age=50).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, public", None),
            ("max-age=600, no-cache, stale-while-revalidate=60, No-Store", None),
            ("max-age=600", "no-store"),
        ):
            for shared in (True, False):
                decision = evaluate(response, request, shared=shared, age=0)
                self.assertEqual(decision.action, CacheAction.BYPASS, (response, request))

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(evaluate("private, max-age=60", shared=True, age=0).action, CacheAction.BYPASS)
        self.assertEqual(
            evaluate("private, max-age=60", shared=False, age=0).action, CacheAction.STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(evaluate("no-cache, max-age=60", shared=False, age=0).action, CacheAction.REVALIDATE)
        self.assertEqual(evaluate("max-age=60", "no-cache", shared=False, age=0).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, shared=False, age=75).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(header, shared=False, age=90).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(header, shared=False, age=91).action, CacheAction.REVALIDATE)

    def test_s_maxage_disables_stale_serving_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, shared=True, age=70).action, CacheAction.REVALIDATE)
        # Private caches ignore s-maxage, so the response is stale but within the window.
        self.assertEqual(evaluate(header, shared=False, age=10).action, CacheAction.SERVE_STALE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(evaluate("max-age=600", "max-age=10", shared=False, age=20).action, CacheAction.REVALIDATE)
        self.assertEqual(
            evaluate("max-age=600, immutable", "max-age=0", shared=False, age=20).action,
            CacheAction.STORE_FRESH,
        )

    def test_malformed_headers_do_not_crash(self) -> None:
        self.assertEqual(evaluate("max-age=-60", shared=False, age=0).action, CacheAction.REVALIDATE)
        self.assertEqual(evaluate("max-age=1.5", shared=True, age=0).action, CacheAction.REVALIDATE)
        self.assertEqual(
            evaluate("max-age=0, stale-while-revalidate=-5", shared=False, age=1).action,
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            evaluate("max-age=60", "max-age=oops", shared=False, age=30).action, CacheAction.STORE_FRESH
        )
        for garbage in ('max-age="unterminated', "=,=,==", "\x00max-age=5", ",,,"):
            decision = evaluate(garbage, garbage, shared=True, age=0)
            self.assertIn(decision.action, set(CacheAction))

    def test_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        self.assertEqual(evaluate(*args, shared=True, age=70), evaluate(*args, shared=True, age=70))


if __name__ == "__main__":
    unittest.main()
