import unittest

from repo_ready.http_cache_validator_d25o4_159 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=60, s-maxage=120, stale-while-revalidate=30, "
            "immutable, no-cache, no-store, private"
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

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, IMMUTABLE")
        self.assertEqual((cc.max_age, cc.s_maxage), (10, 20))
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('max-age="15", private="Set-Cookie, X-Id", no-cache="A"')
        self.assertEqual(cc.max_age, 15)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedDirectiveTest(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", '"-3"', " "):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_directive_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = decide_cache_action("max-age=-10", age=0, shared=False)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_forces_revalidation_in_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=oops"
        self.assertEqual(decide_cache_action(header, age=0, shared=True).action, "revalidate")
        self.assertEqual(decide_cache_action(header, age=0, shared=False).action, "store_fresh")

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=10, stale-while-revalidate=1.5", age=12, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=60", "max-age=x", age=30, shared=False)
        self.assertEqual(decision.action, "store_fresh")

    def test_garbage_header_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,==,=5", "max-age==5", "\x00;;"):
            with self.subTest(header=header):
                self.assertIn(decide_cache_action(header, age=0, shared=True).action, ACTIONS)


class FreshnessTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide_cache_action(header, age=300, shared=True).action, "store_fresh")
        self.assertEqual(decide_cache_action(header, age=300, shared=False).action, "revalidate")

    def test_lifetime_defaults_to_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)
        self.assertEqual(decide_cache_action("public", age=0, shared=True).action, "revalidate")

    def test_current_age(self) -> None:
        age = current_age(date_value=100, request_time=98, response_time=102, now=150, age_value=10)
        # corrected initial age = max(2, 10 + 4) = 14; resident time = 48.
        self.assertEqual(age, 62)

    def test_current_age_ignores_clock_skew(self) -> None:
        age = current_age(date_value=500, request_time=100, response_time=100, now=130)
        self.assertEqual(age, 30)

    def test_current_age_rejects_negative_age_value(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=0, response_time=0, now=0, age_value=-1)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action("max-age=60", age=59, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 59))

    def test_response_at_lifetime_is_stale(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", age=60, shared=False).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, s-maxage=600, stale-while-revalidate=60, immutable, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide_cache_action(header, age=0, shared=shared).action, "bypass")
        self.assertEqual(decide_cache_action("max-age=600", "NO-STORE", age=0, shared=False).action, "bypass")
        self.assertEqual(decide_cache_action("no-cache, no-store", age=0, shared=False).action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_cache_action(header, age=0, shared=True).action, "bypass")
        self.assertEqual(decide_cache_action(header, age=0, shared=False).action, "store_fresh")

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide_cache_action("no-cache, max-age=60", age=0, shared=False).action, "revalidate")

    def test_request_no_cache_and_max_age_revalidate(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", "no-cache", age=0, shared=False).action, "revalidate")
        self.assertEqual(decide_cache_action("max-age=60", "max-age=10", age=20, shared=False).action, "revalidate")
        self.assertEqual(decide_cache_action("max-age=60", "max-age=10", age=10, shared=False).action, "store_fresh")

    def test_immutable_fresh_response_skips_request_revalidation(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide_cache_action(header, "no-cache", age=10, shared=False).action, "store_fresh")
        self.assertEqual(decide_cache_action(header, "no-cache", age=600, shared=False).action, "revalidate")

    def test_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide_cache_action(header, age=60, shared=False).action, "serve_stale")
        self.assertEqual(decide_cache_action(header, age=90, shared=False).action, "serve_stale")
        self.assertEqual(decide_cache_action(header, age=91, shared=False).action, "revalidate")

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide_cache_action(header, age=110, shared=True).action, "serve_stale")
        self.assertEqual(decide_cache_action(header, age=110, shared=False).action, "revalidate")

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=100")
        first = decide_cache_action(*args, age=70, shared=True)
        self.assertEqual(first, decide_cache_action(*args, age=70, shared=True))
        self.assertEqual(first.action, "serve_stale")


if __name__ == "__main__":
    unittest.main()
