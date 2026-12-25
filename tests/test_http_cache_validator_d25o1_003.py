import unittest

from repo_ready.http_cache_validator_d25o1_003 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
)

# A response received instantly at t=1000 and evaluated `elapsed` seconds later.
TIMES = {"request_time": 1000.0, "response_time": 1000.0}


def decide(response_header, elapsed, **kwargs):
    return evaluate(response_header, now=1000.0 + elapsed, **TIMES, **kwargs)


class TestParseCacheControl(unittest.TestCase):
    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache and cc.no_store and cc.immutable)
        self.assertTrue(cc.private and cc.public)
        self.assertEqual(cc.malformed, ())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=99, x-custom=1")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertEqual(cc.max_age, 0)
        self.assertEqual(cc.s_maxage, 0)
        self.assertEqual(cc.stale_while_revalidate, 0)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_and_non_ascii_values(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=٣")
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,"unterminated, max-age==3,;;')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-1", 0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_grants_no_window(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=1e3", 20)
        self.assertEqual(decision.action, REVALIDATE)

    def test_invalid_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(**TIMES, now=1010.0, age="-30"), 10.0)
        self.assertEqual(current_age(**TIMES, now=1010.0, age="ten"), 10.0)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        cc = CacheControl()
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=1000.0, expires=1090.0), 90
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=1000.0, expires=900.0), 0
        )
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_current_age_rfc9111_calculation(self) -> None:
        age = current_age(
            request_time=1000.0,
            response_time=1002.0,
            now=1012.0,
            date=995.0,
            age="3, 50",
        )
        # apparent_age = 7, corrected_age_value = 3 + 2 = 5, resident = 10.
        self.assertEqual(age, 17.0)


class TestEvaluate(unittest.TestCase):
    def test_fresh_then_stale(self) -> None:
        self.assertEqual(decide("max-age=60", 30).action, STORE_FRESH)
        decision = decide("max-age=60", 60)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 60.0)

    def test_s_maxage_override_in_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, 50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, 50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, public, immutable, no-cache"
        self.assertEqual(decide(header, 1).action, BYPASS)
        self.assertEqual(decide(header, 1, shared=True).action, BYPASS)
        decision = decide("max-age=600", 1, request_header="No-Store")
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, public, max-age=60"
        self.assertEqual(decide(header, 1, shared=True).action, BYPASS)
        self.assertEqual(decide(header, 1, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", 1).action, REVALIDATE)
        decision = decide("max-age=60", 1, request_header="no-cache")
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, 59).action, STORE_FRESH)
        self.assertEqual(decide(header, 60).action, SERVE_STALE)
        self.assertEqual(decide(header, 89).action, SERVE_STALE)
        self.assertEqual(decide(header, 90).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, no-cache"
        self.assertEqual(decide(header, 70).action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        reload = {"request_header": "max-age=0"}
        self.assertEqual(decide("max-age=600", 5, **reload).action, REVALIDATE)
        immutable = "max-age=600, immutable"
        self.assertEqual(decide(immutable, 5, **reload).action, STORE_FRESH)
        force = {"request_header": "no-cache"}
        self.assertEqual(decide(immutable, 5, **force).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", 75, shared=True)
        second = decide("max-age=60, stale-while-revalidate=30", 75, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
