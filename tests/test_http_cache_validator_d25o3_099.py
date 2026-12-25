import unittest

from repo_ready.http_cache_validator_d25o3_099 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_every_directive_case_insensitively(self) -> None:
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

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", public')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_multiple_field_lines_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "no-cache"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_cache)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("max-age=5, community=UCI, x-ext")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_age_directive_without_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_conflicting_duplicates_are_malformed(self) -> None:
        self.assertIsNone(parse_cache_control("max-age=5, max-age=10").max_age)
        self.assertIsNone(parse_cache_control("max-age=x, max-age=10").max_age)
        self.assertEqual(parse_cache_control("max-age=5, MAX-AGE=5").max_age, 5)

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="', "=,=,=", '"""', "max-age==5", "\x00, ;"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide_cache_action(None, "max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_s_maxage_makes_response_stale_for_shared_cache(self) -> None:
        response = "max-age=60, s-maxage=1.5"
        self.assertEqual(decide_cache_action(None, response, age=5, shared=True).action, "revalidate")
        self.assertEqual(decide_cache_action(None, response, age=5, shared=False).action, "store_fresh")

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=oops", "max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, "store_fresh")

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        decision = decide_cache_action(
            None, "max-age=10, stale-while-revalidate=-5", age=12, shared=False
        )
        self.assertEqual(decision.action, "revalidate")

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds('"0"'), 0)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-0"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = "max-age=60, s-maxage=600"
        shared = decide_cache_action(None, response, age=300, shared=True)
        private = decide_cache_action(None, response, age=300, shared=False)
        self.assertEqual((shared.action, shared.freshness_lifetime), ("store_fresh", 600))
        self.assertEqual((private.action, private.freshness_lifetime), ("revalidate", 60))

    def test_s_maxage_shorter_than_max_age(self) -> None:
        decision = decide_cache_action(None, "max-age=600, s-maxage=0", age=1, shared=True)
        self.assertEqual(decision.action, "revalidate")

    def test_no_directive_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_follows_rfc_9111_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1050, date_value=990, age_value="5"
        )
        # apparent 12, corrected age value 5 + 2 = 7, initial 12, resident 48.
        self.assertEqual(age, 60)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(request_time=0, response_time=1, now=11, date_value=1, age_value="100")
        self.assertEqual(age, 111)

    def test_malformed_age_header_is_ignored(self) -> None:
        for value in ("-5", "abc", "3.2"):
            with self.subTest(value=value):
                self.assertEqual(
                    current_age(request_time=0, response_time=0, now=10, age_value=value), 10
                )

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(request_time=10, response_time=5, now=0, date_value=100)
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        cases = [
            (None, "no-store, max-age=600, immutable, public"),
            (None, "max-age=600, stale-while-revalidate=60, No-Store"),
            ("no-store", "max-age=600"),
            ("no-store, no-cache", "no-cache"),
        ]
        for request, response in cases:
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    decision = decide_cache_action(request, response, age=0, shared=shared)
                    self.assertEqual(decision.action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = "private, max-age=60"
        self.assertEqual(decide_cache_action(None, response, age=0, shared=True).action, "bypass")
        self.assertEqual(
            decide_cache_action(None, response, age=0, shared=False).action, "store_fresh"
        )

    def test_public_response_is_stored_by_shared_cache(self) -> None:
        decision = decide_cache_action(None, "public, max-age=60", age=10, shared=True)
        self.assertEqual(decision.action, "store_fresh")

    def test_response_no_cache_requires_revalidation(self) -> None:
        decision = decide_cache_action(None, "no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(
            decide_cache_action("no-cache", "max-age=600", age=0, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=10", "max-age=600", age=20, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=30", "max-age=600", age=20, shared=False).action,
            "store_fresh",
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(
            decide_cache_action("no-cache", response, age=10, shared=False).action, "store_fresh"
        )
        self.assertEqual(
            decide_cache_action("no-cache", response, age=700, shared=False).action, "revalidate"
        )

    def test_freshness_boundary(self) -> None:
        self.assertEqual(decide_cache_action(None, "max-age=60", age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide_cache_action(None, "max-age=60", age=60, shared=False).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        actions = [
            decide_cache_action(None, response, age=age, shared=True).action
            for age in (59, 60, 90, 91)
        ]
        self.assertEqual(actions, ["store_fresh", "serve_stale", "serve_stale", "revalidate"])

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action("no-cache", response, age=70, shared=False).action, "revalidate")
        self.assertEqual(
            decide_cache_action(None, "no-cache, " + response, age=70, shared=False).action,
            "revalidate",
        )

    def test_decision_reports_lifetime_and_age(self) -> None:
        decision = decide_cache_action(
            CacheControl(), parse_cache_control("max-age=60"), age=-5, shared=False
        )
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.reason, "response is fresh")


if __name__ == "__main__":
    unittest.main()
