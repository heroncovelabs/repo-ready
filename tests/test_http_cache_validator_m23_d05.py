import unittest

from repo_ready.http_cache_validator_m23_d05 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, Vary"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_huge_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ["-1", "1.5", "abc", "", " ", "+5", "1e3", "٣"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-10, s-maxage=1.5, stale-while-revalidate, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,"unterminated, max-age==3, \\')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = decide_cache_action(
            "max-age=abc, stale-while-revalidate=600", current_age=0, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        response = "max-age=60, s-maxage=-1"
        self.assertEqual(
            decide_cache_action(response, current_age=10, shared=False).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide_cache_action(response, current_age=10, shared=True).action,
            REVALIDATE,
        )

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age="-5")
        self.assertEqual(age, 10)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        self.assertEqual(
            freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600
        )

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(
            freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60
        )

    def test_falls_back_to_expires(self) -> None:
        self.assertEqual(
            freshness_lifetime(None, shared=True, date=1000, expires=1300), 300
        )
        self.assertEqual(
            freshness_lifetime(None, shared=True, date=1000, expires=900), 0
        )

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1050, date=990, age=5
        )
        # apparent_age = 12, corrected_age_value = 5 + 2 = 7, resident = 48
        self.assertEqual(age, 60)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(request_time=0, response_time=0, now=10, date=0, age="100")
        self.assertEqual(age, 110)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide_cache_action("max-age=60", current_age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.is_fresh)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        decision = decide_cache_action("max-age=60", current_age=61, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.is_fresh)

    def test_s_maxage_override_decides_freshness(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(
            decide_cache_action(response, current_age=50, shared=True).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide_cache_action(response, current_age=50, shared=False).action,
            REVALIDATE,
        )

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, no-cache, max-age=600, immutable, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide_cache_action(response, current_age=0, shared=shared)
                self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action(
            "max-age=600", request="No-Store", current_age=0, shared=False
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(
            decide_cache_action(
                "private, max-age=60", current_age=0, shared=True
            ).action,
            BYPASS,
        )
        self.assertEqual(
            decide_cache_action(
                "private, max-age=60", current_age=0, shared=False
            ).action,
            STORE_FRESH,
        )

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(
            decide_cache_action(
                "no-cache, max-age=60", current_age=0, shared=False
            ).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action(
                "max-age=60", request="no-cache", current_age=0, shared=False
            ).action,
            REVALIDATE,
        )

    def test_request_max_age_forces_revalidation(self) -> None:
        decision = decide_cache_action(
            "max-age=600", request="max-age=5", current_age=10, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_fresh_immutable_ignores_request_no_cache(self) -> None:
        decision = decide_cache_action(
            "max-age=600, immutable", request="no-cache", current_age=10, shared=False
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_stale_immutable_revalidates(self) -> None:
        decision = decide_cache_action(
            "max-age=60, immutable", current_age=100, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)


class StaleWhileRevalidateTest(unittest.TestCase):
    RESPONSE = "max-age=60, stale-while-revalidate=30"

    def test_serves_stale_within_window(self) -> None:
        decision = decide_cache_action(self.RESPONSE, current_age=75, shared=True)
        self.assertEqual(decision.action, SERVE_STALE)

    def test_fresh_before_window(self) -> None:
        decision = decide_cache_action(self.RESPONSE, current_age=59, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_revalidates_after_window(self) -> None:
        decision = decide_cache_action(self.RESPONSE, current_age=90, shared=True)
        self.assertEqual(decision.action, REVALIDATE)

    def test_must_revalidate_forbids_stale(self) -> None:
        decision = decide_cache_action(
            self.RESPONSE + ", must-revalidate", current_age=75, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_forbids_stale_in_shared_cache_only(self) -> None:
        response = "max-age=60, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(
            decide_cache_action(response, current_age=75, shared=True).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action(response, current_age=75, shared=False).action,
            SERVE_STALE,
        )

    def test_no_cache_overrides_stale_window(self) -> None:
        decision = decide_cache_action(
            self.RESPONSE + ", no-cache", current_age=75, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_negative_current_age_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide_cache_action(self.RESPONSE, current_age=-1, shared=False)


if __name__ == "__main__":
    unittest.main()
