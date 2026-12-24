import unittest

from repo_ready.http_cache_validator_m23_a05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_quoted_values_and_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=1")
        self.assertEqual(cc.max_age, 1)
        self.assertEqual(cc.invalid, ())

    def test_large_value_is_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_parse_delta_seconds_rejects_bad_values(self) -> None:
        for value in (None, "", " ", "-1", "+5", "1.5", "abc", "1e3", "٣"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_malformed_directives_recorded(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control(',,, =, "unterminated, max-age=abc')
        self.assertIsInstance(cc, CacheControl)

    def test_invalid_max_age_is_stale(self) -> None:
        decision = evaluate_cache(None, "max-age=abc", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("invalid response directive: max-age", decision.reasons)

    def test_invalid_s_maxage_is_stale_in_shared_cache_only(self) -> None:
        header = "max-age=60, s-maxage=-5"
        self.assertEqual(evaluate_cache(None, header, shared=True, age=10).action, REVALIDATE)
        self.assertEqual(evaluate_cache(None, header, shared=False, age=10).action, STORE_FRESH)

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        header = "max-age=10, stale-while-revalidate=-30"
        self.assertEqual(evaluate_cache(None, header, shared=False, age=15).action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_minus_date_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=900, date=1000), 0)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1300, date=1000), 5)

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            age_value=10, date_value=1000, request_time=1000, response_time=1002, now=1050
        )
        # corrected_initial_age = max(2, 10 + 2) = 12; resident_time = 48.
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(
            age_value=0, date_value=900, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)


class EvaluateCacheTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = evaluate_cache(None, "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_stale_response(self) -> None:
        self.assertEqual(evaluate_cache(None, "max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_s_maxage_override_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate_cache(None, header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(evaluate_cache(None, header, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(evaluate_cache(None, header, shared=shared, age=0).action, BYPASS)
        self.assertEqual(evaluate_cache("No-Store", "max-age=600", shared=False, age=0).action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(evaluate_cache(None, "no-cache, no-store", shared=False, age=0).action, BYPASS)

    def test_private_response(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(evaluate_cache(None, header, shared=True, age=0).action, BYPASS)
        self.assertEqual(evaluate_cache(None, header, shared=False, age=0).action, STORE_FRESH)

    def test_authorized_request_in_shared_cache(self) -> None:
        def action(header: str) -> str:
            return evaluate_cache(None, header, shared=True, age=0, authorization=True).action

        self.assertEqual(action("max-age=60"), BYPASS)
        self.assertEqual(action("public, max-age=60"), STORE_FRESH)
        self.assertEqual(action("s-maxage=60"), STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(evaluate_cache(None, "no-cache, max-age=600", shared=False, age=0).action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        self.assertEqual(evaluate_cache("no-cache", "max-age=600", shared=False, age=0).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(evaluate_cache("no-cache", header, shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(evaluate_cache("no-cache", header, shared=False, age=700).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(evaluate_cache("max-age=5", "max-age=600", shared=False, age=10).action, REVALIDATE)
        self.assertEqual(evaluate_cache("max-age=50", "max-age=600", shared=False, age=10).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate_cache(None, header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(evaluate_cache(None, header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(evaluate_cache(None, header, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(evaluate_cache(None, header, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, no-cache"
        self.assertEqual(evaluate_cache(None, header, shared=False, age=70).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=-1", "Max-Age=60, s-maxage=x, stale-while-revalidate=5")
        first = evaluate_cache(*args, shared=True, age=10)
        self.assertEqual(first, evaluate_cache(*args, shared=True, age=10))
        self.assertEqual(
            first.reasons,
            (
                "invalid request directive: max-age",
                "invalid response directive: s-maxage",
                "response is stale",
            ),
        )


if __name__ == "__main__":
    unittest.main()
