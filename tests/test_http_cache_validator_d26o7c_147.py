import unittest

from repo_ready.http_cache_validator_d26o7c_147 import (
    DELTA_SECONDS_MAX,
    CacheAction,
    CacheControl,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "Immutable, Private, PUBLIC, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.invalid, ())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, community=\"UCI\""), CacheControl())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_malformed_delta_seconds_recorded(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate, no-store")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.invalid, ("max-age=-1", "s-maxage=1.5", "stale-while-revalidate"))


class TestParseDeltaSeconds(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds('"7"'), 7)

    def test_overflow_is_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 30), DELTA_SECONDS_MAX)

    def test_malformed(self) -> None:
        for value in (None, "", "-5", "+5", "1.0", "abc", "1e3", "١", '"', '""'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1300), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=10")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=1000), 10)

    def test_invalid_freshness_is_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=1000), 0)
        shared_cc = parse_cache_control("s-maxage=-10, max-age=60")
        self.assertEqual(freshness_lifetime(shared_cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(shared_cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 30
        age = current_age(request_time=98, response_time=100, now=130, date=95, age_header="10")
        self.assertEqual(age, 42)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=50, age_header="3")
        self.assertEqual(age, 50)

    def test_clock_skew_and_missing_headers(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=110, date=200), 10)
        self.assertEqual(current_age(request_time=100, response_time=100, now=100), 0)

    def test_malformed_age_header_ignored(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            with self.subTest(header=header):
                self.assertEqual(
                    current_age(request_time=0, response_time=0, now=7, age_header=header), 7
                )


class TestEvaluate(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = evaluate(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(evaluate(None, "max-age=60", shared=False, age=60).action, CacheAction.REVALIDATE)

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(None, header, shared=True, age=50).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate(None, header, shared=False, age=50).action, CacheAction.REVALIDATE)

    def test_no_store_precedence(self) -> None:
        cases = [
            (None, "no-store, max-age=600, immutable, stale-while-revalidate=60"),
            (None, "max-age=600, NO-STORE, public"),
            ("no-store", "max-age=600, immutable"),
            ("No-Store, max-age=1000", "no-cache"),
        ]
        for request, response in cases:
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    decision = evaluate(request, response, shared=shared, age=0)
                    self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(evaluate(None, "private, max-age=60", shared=True, age=0).action, CacheAction.BYPASS)
        self.assertEqual(
            evaluate(None, "private, max-age=60", shared=False, age=0).action, CacheAction.STORE_FRESH
        )
        self.assertEqual(
            evaluate(None, "public, max-age=60", shared=True, age=0).action, CacheAction.STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(evaluate(None, "no-cache, max-age=60", shared=False, age=0).action, CacheAction.REVALIDATE)
        self.assertEqual(evaluate("no-cache", "max-age=60", shared=False, age=0).action, CacheAction.REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(evaluate("max-age=0", "max-age=60", shared=False, age=5).action, CacheAction.REVALIDATE)
        self.assertEqual(evaluate("max-age=10", "max-age=60", shared=False, age=5).action, CacheAction.STORE_FRESH)

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(evaluate("no-cache", response, shared=False, age=5).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate("max-age=0", response, shared=False, age=5).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate("no-cache", response, shared=False, age=700).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(None, response, shared=False, age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate(None, response, shared=True, age=75).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(None, response, shared=False, age=90).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(None, response, shared=False, age=91).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_blocked(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            evaluate(None, response + ", must-revalidate", shared=False, age=70).action, CacheAction.REVALIDATE
        )
        self.assertEqual(evaluate("no-cache", response, shared=False, age=70).action, CacheAction.REVALIDATE)
        self.assertEqual(evaluate("max-age=65", response, shared=False, age=70).action, CacheAction.REVALIDATE)

    def test_malformed_headers_do_not_crash(self) -> None:
        malformed = [
            "max-age=-60",
            "max-age=sixty",
            "max-age=1.5",
            "max-age=",
            "max-age",
            's-maxage="',
            "=,=,,",
            "stale-while-revalidate=-1",
        ]
        for header in malformed:
            for shared in (True, False):
                with self.subTest(header=header, shared=shared):
                    decision = evaluate(header, header, shared=shared, age=0)
                    self.assertEqual(decision.freshness_lifetime, 0)
                    self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_max_age_treated_as_stale(self) -> None:
        decision = evaluate(None, "max-age=-60", shared=False, age=0, date=0, expires=3600)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_not_applied(self) -> None:
        decision = evaluate(None, "max-age=10, stale-while-revalidate=abc", shared=False, age=11)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_action_values(self) -> None:
        self.assertEqual(
            [action.value for action in CacheAction],
            ["store_fresh", "revalidate", "serve_stale", "bypass"],
        )


if __name__ == "__main__":
    unittest.main()
