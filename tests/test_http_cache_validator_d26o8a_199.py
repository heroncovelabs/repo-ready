import unittest

from repo_ready.http_cache_validator_d26o8a_199 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


def run(request, response, *, shared=False, now=100, **kwargs):
    """Evaluate a response received at t=0 (no network delay) at time ``now``."""
    return evaluate(request, response, shared=shared, request_time=0, response_time=0, now=now, **kwargs)


class ParseCacheControlTestCase(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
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
                private=True,
                public=True,
                immutable=True,
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="30", no-cache="a\\"b"')
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.invalid, ())

    def test_whitespace_and_unknown_directives(self) -> None:
        cc = parse_cache_control("  max-age = 10 ,x-ext=1,  public ")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTestCase(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", '"-3"', "0x10"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age, public").invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"', "=,=", 'max-age="10', ",,,=5", "\x00\xff"):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_response_max_age_is_stale(self) -> None:
        decision = run(None, "max-age=-10", now=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        cc = parse_cache_control("max-age=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=500, date=0), 0)

    def test_malformed_s_maxage_is_stale_in_shared_cache_only(self) -> None:
        self.assertEqual(run(None, "s-maxage=abc, max-age=600", shared=True).action, REVALIDATE)
        self.assertEqual(run(None, "s-maxage=abc, max-age=600").action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        self.assertEqual(run("max-age=-1", "max-age=600").action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(run(None, "max-age=10, stale-while-revalidate=x", now=20).action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        for value in ("-5", "abc", "1.5", ""):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))
        self.assertEqual(parse_age("7, 9"), 7)
        self.assertEqual(run(None, "max-age=60", now=0, age="-500").current_age, 0)


class FreshnessLifetimeTestCase(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_action(self) -> None:
        self.assertEqual(run(None, "max-age=60, s-maxage=600", shared=True).action, STORE_FRESH)
        self.assertEqual(run(None, "max-age=60, s-maxage=600", shared=False).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=300, date=100), 200)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=50, date=100), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_evaluate_uses_response_time_when_date_missing(self) -> None:
        self.assertEqual(run(None, None, now=10, expires=60).freshness_lifetime, 60)


class CurrentAgeTestCase(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        # apparent_age = 105 - 100 = 5; corrected_age_value = 10 + (105 - 103) = 12
        age = current_age(age_value=10, date=100, request_time=103, response_time=105, now=125)
        self.assertEqual(age, 12 + 20)

    def test_apparent_age_dominates_and_clock_skew_is_clamped(self) -> None:
        self.assertEqual(current_age(age_value=None, date=50, request_time=100, response_time=100, now=100), 50)
        self.assertEqual(current_age(age_value=None, date=500, request_time=100, response_time=100, now=110), 10)


class DecisionTestCase(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = run(None, "max-age=600", age="30", now=100)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 600)
        self.assertEqual(decision.current_age, 130)

    def test_no_store_takes_precedence(self) -> None:
        headers = [
            (None, "no-store, max-age=600, immutable, public"),
            ("no-store", "max-age=600, immutable"),
            ("NO-STORE, max-age=999", "max-age=10, stale-while-revalidate=1000"),
            (None, "no-store, no-cache, private"),
        ]
        for request, response in headers:
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    decision = run(request, response, shared=shared, now=0)
                    self.assertEqual(decision.action, BYPASS)
                    self.assertEqual(decision.reason, "no-store")

    def test_private_response(self) -> None:
        self.assertEqual(run(None, "private, max-age=600", shared=True).action, BYPASS)
        self.assertEqual(run(None, "private, max-age=600", shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(run(None, "no-cache, max-age=600").action, REVALIDATE)
        self.assertEqual(run("no-cache", "max-age=600, immutable").action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(run("max-age=50", "max-age=600").action, REVALIDATE)
        self.assertEqual(run("max-age=500", "max-age=600").action, STORE_FRESH)

    def test_immutable_ignores_request_max_age_while_fresh(self) -> None:
        self.assertEqual(run("max-age=0", "max-age=600, immutable").action, STORE_FRESH)
        self.assertEqual(run("max-age=0", "max-age=60, immutable").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(run(None, response, now=59).action, STORE_FRESH)
        self.assertEqual(run(None, response, now=60).action, SERVE_STALE)
        self.assertEqual(run(None, response, now=90).action, SERVE_STALE)
        self.assertEqual(run(None, response, now=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        self.assertEqual(run(None, "max-age=60, stale-while-revalidate=30, must-revalidate", now=70).action, REVALIDATE)
        response = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(run(None, response, shared=True, now=70).action, REVALIDATE)
        self.assertEqual(run(None, response, shared=False, now=70).action, SERVE_STALE)

    def test_s_maxage_implies_proxy_revalidate(self) -> None:
        response = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(run(None, response, shared=True, now=70).action, REVALIDATE)

    def test_request_max_age_beats_stale_while_revalidate(self) -> None:
        self.assertEqual(run("max-age=65", "max-age=60, stale-while-revalidate=30", now=70).action, REVALIDATE)

    def test_no_freshness_information_is_stale(self) -> None:
        self.assertEqual(run(None, "public", now=0).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, stale-while-revalidate=30")
        self.assertEqual(run(*args, now=70), run(*args, now=70))


if __name__ == "__main__":
    unittest.main()
