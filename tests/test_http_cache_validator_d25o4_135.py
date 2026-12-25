import unittest

from repo_ready.http_cache_validator_d25o4_135 import (
    ACTIONS,
    DELTA_SECONDS_MAX,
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
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "public, max-age=99"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, {"max-age", "s-maxage", "stale-while-revalidate"}
        )

    def test_missing_value_is_rejected(self) -> None:
        for header in ("max-age", "max-age=", 'max-age=""', "max-age= "):
            with self.subTest(header=header):
                self.assertEqual(parse_cache_control(header).invalid, {"max-age"})

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('=,"unterminated, max-age==5, no-store')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-5", shared=False), 0)
        decision = decide_cache_action("max-age=1e3", shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_valid_s_maxage_survives_malformed_max_age_in_shared_cache(self) -> None:
        self.assertEqual(
            freshness_lifetime("max-age=x, s-maxage=50", shared=True), 50
        )
        self.assertEqual(
            freshness_lifetime("max-age=100, s-maxage=-1", shared=True), 0
        )

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds('"42"'), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        self.assertEqual(parse_delta_seconds("9" * 20), DELTA_SECONDS_MAX)
        for bad in ("-1", "1.5", "+3", "", "abc", -1, 1.5, True, None):
            with self.subTest(value=bad):
                self.assertIsNone(parse_delta_seconds(bad))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(header, shared=True), 300)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_expires_minus_date_fallback(self) -> None:
        self.assertEqual(
            freshness_lifetime("", shared=False, date=1000, expires=1600), 600
        )
        self.assertEqual(
            freshness_lifetime("", shared=False, date=1000, expires=900), 0
        )
        self.assertEqual(
            freshness_lifetime("max-age=5", shared=False, date=0, expires=999), 5
        )

    def test_no_freshness_information_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=150, date=95, age="10"
        )
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident = 48
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=70)
        self.assertEqual(age, 30)

    def test_malformed_age_header_is_ignored(self) -> None:
        for bad in ("-3", "abc", "2.5", None):
            with self.subTest(age=bad):
                self.assertEqual(
                    current_age(
                        request_time=0, response_time=0, now=5, age=bad
                    ),
                    5,
                )


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_cache_action("max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertTrue(decision.is_fresh)
        self.assertIn(decision.action, ACTIONS)

    def test_stale_response_is_revalidated(self) -> None:
        decision = decide_cache_action("max-age=60", shared=False, age=60)
        self.assertEqual(decision.action, "revalidate")
        self.assertFalse(decision.is_fresh)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(
            decide_cache_action(header, shared=True, age=50).action,
            "store_fresh",
        )
        self.assertEqual(
            decide_cache_action(header, shared=False, age=50).action,
            "revalidate",
        )

    def test_no_store_takes_precedence(self) -> None:
        header = "public, max-age=600, immutable, stale-while-revalidate=60, no-store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide_cache_action(header, shared=shared, age=0)
                self.assertEqual(decision.action, "bypass")
        decision = decide_cache_action(
            "max-age=600", "no-store, max-age=1000", shared=False, age=0
        )
        self.assertEqual(decision.action, "bypass")
        self.assertEqual(decision.reason, "request no-store")

    def test_no_store_beats_no_cache(self) -> None:
        decision = decide_cache_action("no-cache, no-store", shared=False, age=0)
        self.assertEqual(decision.action, "bypass")

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(
            decide_cache_action(header, shared=True, age=0).action, "bypass"
        )
        self.assertEqual(
            decide_cache_action(header, shared=False, age=0).action,
            "store_fresh",
        )

    def test_response_no_cache_forces_revalidation(self) -> None:
        decision = decide_cache_action("no-cache, max-age=60", shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_request_no_cache_and_immutable(self) -> None:
        self.assertEqual(
            decide_cache_action(
                "max-age=60", "no-cache", shared=False, age=0
            ).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action(
                "max-age=60, immutable", "No-Cache", shared=False, age=0
            ).action,
            "store_fresh",
        )
        self.assertEqual(
            decide_cache_action(
                "max-age=60, immutable", "no-cache", shared=False, age=90
            ).action,
            "revalidate",
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(
            decide_cache_action(
                "max-age=600", "max-age=30", shared=False, age=31
            ).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action(
                "max-age=600", "max-age=bogus", shared=False, age=31
            ).action,
            "store_fresh",
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        cases = {59: "store_fresh", 60: "serve_stale", 90: "serve_stale", 91: "revalidate"}
        for age, action in cases.items():
            with self.subTest(age=age):
                self.assertEqual(
                    decide_cache_action(header, shared=False, age=age).action,
                    action,
                )

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        self.assertEqual(
            decide_cache_action(
                "max-age=60, stale-while-revalidate=30, must-revalidate",
                shared=False,
                age=70,
            ).action,
            "revalidate",
        )
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(
            decide_cache_action(header, shared=True, age=70).action, "revalidate"
        )
        self.assertEqual(
            decide_cache_action(
                "max-age=60, proxy-revalidate, stale-while-revalidate=30",
                shared=True,
                age=70,
            ).action,
            "revalidate",
        )

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide_cache_action(
            "max-age=60, stale-while-revalidate=-10", shared=False, age=65
        )
        self.assertEqual(decision.action, "revalidate")

    def test_accepts_parsed_cache_control(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(
            decide_cache_action(cc, CacheControl(), shared=True, age=1).action,
            "store_fresh",
        )

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        first = decide_cache_action(*args, shared=True, age=75)
        second = decide_cache_action(*args, shared=True, age=75)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
