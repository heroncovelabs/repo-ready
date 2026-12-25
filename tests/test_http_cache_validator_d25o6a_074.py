import unittest

from repo_ready.http_cache_validator_d25o6a_074 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTests(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public, Must-Revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                must_revalidate=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="60"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=5, community=\"UCI\"")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedDirectiveTests(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "+5", "1e3"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertIsNone(parse_delta_seconds(None))
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_malformed_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate, no-store")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_then_valid_duplicate_keeps_first(self) -> None:
        cc = parse_cache_control("max-age=oops, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_invalid_max_age_is_treated_as_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-1", shared=False, expires=200, date=100), 0)
        decision = decide_cache_action("max-age=abc", age=0, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide_cache_action('="=,,max-age==,"unterminated', age=5, shared=True)
        self.assertIn(decision.action, ACTIONS)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(date=100, request_time=100, response_time=100, now=110, age_header="-30")
        self.assertEqual(age, 10)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60)

    def test_invalid_s_maxage_makes_shared_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-1", shared=True), 0)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-1", shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True, expires=1600, date=1000), 600)
        self.assertEqual(freshness_lifetime(None, shared=True, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(None, shared=True), 0)


class CurrentAgeTests(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(date=995, request_time=1000, response_time=1002, now=1050, age_header="10")
        # corrected_initial_age = max(7, 10 + 2) = 12; resident_time = 48
        self.assertEqual(age, 60)

    def test_apparent_age_never_negative(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class DecideCacheActionTests(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_cache_action("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", age=60, shared=False).action, "revalidate")

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide_cache_action(header, age=120, shared=True).action, "store_fresh")
        self.assertEqual(decide_cache_action(header, age=120, shared=False).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, stale-while-revalidate=60, public"
        self.assertEqual(decide_cache_action(header, age=0, shared=True).action, "bypass")
        self.assertEqual(decide_cache_action(header, age=0, shared=False).action, "bypass")
        decision = decide_cache_action("max-age=600, immutable", age=0, shared=False, request="no-store")
        self.assertEqual(decision.action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide_cache_action("private, max-age=60", age=0, shared=True).action, "bypass")
        self.assertEqual(
            decide_cache_action("private, max-age=60", age=0, shared=False).action, "store_fresh"
        )

    def test_response_no_cache_revalidates(self) -> None:
        decision = decide_cache_action("no-cache, max-age=600, immutable", age=0, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide_cache_action(header, age=75, shared=False).action, "serve_stale")
        self.assertEqual(decide_cache_action(header, age=90, shared=False).action, "serve_stale")
        self.assertEqual(decide_cache_action(header, age=91, shared=False).action, "revalidate")

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide_cache_action(header, age=70, shared=False).action, "revalidate")

    def test_request_directives(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", age=10, shared=True, request="No-Cache").action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=600", age=10, shared=True, request="max-age=5").action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=600", age=10, shared=True, request="max-age=-5").action,
            "store_fresh",
        )

    def test_fresh_immutable_ignores_request_revalidation(self) -> None:
        header = "max-age=600, immutable"
        decision = decide_cache_action(header, age=10, shared=False, request="no-cache, max-age=0")
        self.assertEqual(decision.action, "store_fresh")
        decision = decide_cache_action(header, age=600, shared=False, request="no-cache")
        self.assertEqual(decision.action, "revalidate")

    def test_accepts_parsed_cache_control(self) -> None:
        decision = decide_cache_action(CacheControl(max_age=30), age=5, shared=True)
        self.assertEqual(decision.action, "store_fresh")

    def test_decisions_are_deterministic(self) -> None:
        header = "max-age=60, s-maxage=30, stale-while-revalidate=10"
        first = decide_cache_action(header, age=35, shared=True)
        self.assertEqual(first, decide_cache_action(header, age=35, shared=True))
        self.assertEqual(first.action, "serve_stale")


if __name__ == "__main__":
    unittest.main()
