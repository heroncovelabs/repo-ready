import unittest

from repo_ready.http_cache_validator_d27o9b_147 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
)


def decide(response, request=None, *, shared=False, age_seconds=0, **kwargs):
    """Evaluate a response received at t=1000 and looked up ``age_seconds`` later."""
    return evaluate_cache(
        response,
        request,
        shared=shared,
        now=1000 + age_seconds,
        response_time=1000,
        **kwargs,
    )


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

    def test_quoted_arguments_and_unknown_directives(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="30", foo=bar')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=+5",
            "max-age=²",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('==,"unterminated, s-maxage=-3, ,=,\\')
        self.assertIsNone(cc.s_maxage)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-60", age_seconds=1)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_max_age_overrides_expires(self) -> None:
        decision = decide("max-age=1.5", expires=2000, age_seconds=1)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("s-maxage=x, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-5", age_seconds=12)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(now=1005, response_time=1000, age="-7"), 5)


class FreshnessAndAgeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_action(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(header, shared=True, age_seconds=120).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age_seconds=120).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_current_age_uses_corrected_initial_age(self) -> None:
        age = current_age(
            now=1100, response_time=1000, request_time=990, date=980, age="15"
        )
        # apparent 20, corrected age value 15 + 10 = 25, resident 100
        self.assertEqual(age, 125)

    def test_current_age_ignores_clock_skew(self) -> None:
        self.assertEqual(current_age(now=1000, response_time=1000, date=1050), 0)


class EvaluateCacheTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age_seconds=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", age_seconds=60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, no-cache, stale-while-revalidate=60, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, shared=shared).action, BYPASS)
        self.assertEqual(decide("max-age=600", "NO-STORE").action, BYPASS)

    def test_private_response(self) -> None:
        header = "private, public, max-age=60"
        self.assertEqual(decide(header, shared=True).action, BYPASS)
        self.assertEqual(decide(header, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age_seconds=59).action, STORE_FRESH)
        self.assertEqual(decide(header, age_seconds=60).action, SERVE_STALE)
        self.assertEqual(decide(header, age_seconds=89).action, SERVE_STALE)
        self.assertEqual(decide(header, age_seconds=90).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age_seconds=70).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=10", age_seconds=20).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", age_seconds=20).action, STORE_FRESH)

    def test_immutable_ignores_reload_but_not_force_reload(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, "max-age=0", age_seconds=20).action, STORE_FRESH)
        self.assertEqual(decide(header, "no-cache", age_seconds=20).action, REVALIDATE)
        self.assertEqual(decide(header, age_seconds=600).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        header = "max-age=60, s-maxage=90, stale-while-revalidate=10"
        first = decide(header, shared=True, age_seconds=95, age="3")
        self.assertEqual(first, decide(header, shared=True, age_seconds=95, age="3"))
        self.assertEqual(first.action, SERVE_STALE)
        self.assertEqual(first.current_age, 98)


if __name__ == "__main__":
    unittest.main()
