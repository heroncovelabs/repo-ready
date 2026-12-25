import unittest

from repo_ready.http_cache_validator_d25o2_159 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


def decide(response: str, *, shared: bool, age: float, request: str = "", **kwargs):
    return decide_cache_action(
        parse_cache_control(request),
        parse_cache_control(response),
        shared=shared,
        age=age,
        **kwargs,
    )


class ParseTest(unittest.TestCase):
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
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_quoted_arguments(self) -> None:
        cc = parse_cache_control(['private="Set-Cookie, X-Id"', 'max-age="45"'])
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, community=UCI, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedTest(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_are_rejected(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age", "max-age="):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_directives_are_all_recorded(self) -> None:
        cc = parse_cache_control(
            "s-maxage=-5, stale-while-revalidate=1e3, max-age=+7, no-cache"
        )
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate", "max-age"))
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_cache)

    def test_malformed_duplicate_overrides_valid_value(self) -> None:
        cc = parse_cache_control("max-age=60, max-age=-1")
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide("max-age=abc", shared=False, age=0, expires=200, date=100)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_s_maxage_makes_response_stale_in_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=60, s-maxage=-1", shared=True, age=1).action, "revalidate")
        self.assertEqual(decide("max-age=60, s-maxage=-1", shared=False, age=1).action, "store_fresh")

    def test_malformed_stale_while_revalidate_grants_no_window(self) -> None:
        self.assertEqual(
            decide("max-age=10, stale-while-revalidate=x", shared=False, age=15).action,
            "revalidate",
        )

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age="-3")
        self.assertEqual(age, 10)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1000, date=0), 60)

    def test_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True, expires=150, date=100), 50)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True, expires=50, date=100), 0)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(request_time=100, response_time=102, now=110, date=101, age="20")
        self.assertEqual(age, 22 + 8)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(request_time=100, response_time=100, now=105, date=90)
        self.assertEqual(age, 15)


class DecisionTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide("max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide("max-age=60", shared=False, age=60).action, "revalidate")

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=True, age=50).action, "store_fresh")
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=False, age=50).action, "revalidate")
        self.assertEqual(decide("max-age=100, s-maxage=10", shared=True, age=50).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, no-cache, max-age=600, stale-while-revalidate=60, immutable, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, shared=shared, age=0).action, "bypass")
        self.assertEqual(decide("max-age=600", request="no-store", shared=False, age=0).action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, age=0).action, "bypass")
        self.assertEqual(decide("private, max-age=60", shared=False, age=0).action, "store_fresh")

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", shared=False, age=0).action, "revalidate")
        self.assertEqual(decide("max-age=60", request="no-cache", shared=True, age=0).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, shared=True, age=59).action, "store_fresh")
        self.assertEqual(decide(response, shared=True, age=60).action, "serve_stale")
        self.assertEqual(decide(response, shared=True, age=89).action, "serve_stale")
        self.assertEqual(decide(response, shared=True, age=90).action, "revalidate")

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(response, shared=True, age=110).action, "serve_stale")
        self.assertEqual(decide(response, shared=False, age=110).action, "revalidate")

    def test_request_max_age_limits_fresh_responses(self) -> None:
        self.assertEqual(decide("max-age=600", request="max-age=0", shared=False, age=5).action, "revalidate")
        self.assertEqual(decide("max-age=600", request="max-age=10", shared=False, age=5).action, "store_fresh")

    def test_immutable_ignores_request_max_age_but_not_no_cache(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide(response, request="max-age=0", shared=False, age=5).action, "store_fresh")
        self.assertEqual(decide(response, request="no-cache", shared=False, age=5).action, "revalidate")

    def test_expires_based_freshness(self) -> None:
        decision = decide("public", shared=True, age=30, expires=160, date=100)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", shared=True, age=70)
        second = decide("max-age=60, stale-while-revalidate=30", shared=True, age=70)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
