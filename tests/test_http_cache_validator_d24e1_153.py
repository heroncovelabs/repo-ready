import unittest

from repo_ready.http_cache_validator_d24e1_153 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def _decide(request: str, response: str, *, age: int, shared: bool) -> str:
    return decide(
        parse_cache_control(request),
        parse_cache_control(response),
        age=age,
        shared=shared,
    ).action


class ParseCacheControlTest(unittest.TestCase):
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_quoted_values_and_qualified_private(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, public").public, True)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999999"), MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_rejects_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )
        self.assertTrue(cc.no_store)

    def test_parse_delta_seconds_rejects_garbage(self) -> None:
        for value in (None, "", "abc", "-1", "+1", "1e3", "١٢"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(_decide("", "max-age=abc", age=0, shared=False), REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        response = parse_cache_control("s-maxage=-1, max-age=60")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(
            date=100, request_time=100, response_time=100, now=110, age_header="-3"
        )
        self.assertEqual(age, 10)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(_decide("", header, age=120, shared=True), STORE_FRESH)
        self.assertEqual(_decide("", header, age=120, shared=False), REVALIDATE)

    def test_no_explicit_freshness_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_uses_age_header_and_response_delay(self) -> None:
        age = current_age(
            date=1000, request_time=1000, response_time=1002, now=1010, age_header="5"
        )
        # corrected_initial_age = max(2, 5 + 2) = 7; resident_time = 8
        self.assertEqual(age, 15)

    def test_apparent_age_dominates_when_larger(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, s-maxage=600, immutable, public, no-store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(_decide("", header, age=0, shared=shared), BYPASS)
        self.assertEqual(_decide("no-store", "max-age=600", age=0, shared=False), BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(_decide("", "no-cache, no-store", age=0, shared=False), BYPASS)

    def test_private_bypasses_only_shared_caches(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(_decide("", header, age=10, shared=True), BYPASS)
        self.assertEqual(_decide("", header, age=10, shared=False), STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(_decide("", "no-cache, max-age=60", age=0, shared=False), REVALIDATE)
        self.assertEqual(_decide("no-cache", "max-age=60", age=0, shared=False), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_decide("", header, age=59, shared=False), STORE_FRESH)
        self.assertEqual(_decide("", header, age=60, shared=False), SERVE_STALE)
        self.assertEqual(_decide("", header, age=89, shared=False), SERVE_STALE)
        self.assertEqual(_decide("", header, age=90, shared=False), REVALIDATE)

    def test_must_revalidate_disables_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(_decide("", header, age=70, shared=False), REVALIDATE)

    def test_request_max_age_forces_revalidation(self) -> None:
        self.assertEqual(_decide("max-age=0", "max-age=60", age=10, shared=False), REVALIDATE)

    def test_immutable_ignores_request_max_age_while_fresh(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(_decide("max-age=0", header, age=10, shared=False), STORE_FRESH)
        self.assertEqual(_decide("no-cache", header, age=10, shared=False), REVALIDATE)
        self.assertEqual(_decide("", header, age=60, shared=False), REVALIDATE)

    def test_decision_reports_lifetime_and_age(self) -> None:
        decision = decide(
            CacheControl(), parse_cache_control("s-maxage=90"), age=12, shared=True
        )
        self.assertEqual(
            (decision.action, decision.freshness_lifetime, decision.current_age),
            (STORE_FRESH, 90, 12),
        )
        self.assertTrue(decision.reason)

    def test_decisions_are_deterministic(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        results = {_decide("", header, age=70, shared=True) for _ in range(5)}
        self.assertEqual(results, {SERVE_STALE})


if __name__ == "__main__":
    unittest.main()
