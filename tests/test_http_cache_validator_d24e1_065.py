import unittest

from repo_ready.http_cache_validator_d24e1_065 import (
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


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, Public"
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

    def test_empty_and_none_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Vary", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_large_values_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "1e3", '"-5"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=x")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-42"))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = decide_cache_action("max-age=-10", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_forces_revalidation_in_shared_cache(self) -> None:
        response = "max-age=100, s-maxage=abc"
        self.assertEqual(
            decide_cache_action(response, age=5, shared=True).action, REVALIDATE
        )
        self.assertEqual(
            decide_cache_action(response, age=5, shared=False).action, STORE_FRESH
        )

    def test_malformed_stale_while_revalidate_ignored(self) -> None:
        decision = decide_cache_action(
            "max-age=10, stale-while-revalidate=-5", age=12, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        self.assertEqual(
            current_age(request_time=0, response_time=0, now=10, age="-3"), 10
        )


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = "max-age=60, s-maxage=600"
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_no_directives_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)

    def test_malformed_returns_none(self) -> None:
        self.assertIsNone(freshness_lifetime("max-age=1.5", shared=False))


class TestCurrentAge(unittest.TestCase):
    def test_uses_age_header_and_response_delay(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=110, date=101, age="30"
        )
        # corrected_initial_age = max(1, 30 + 2) = 32, resident_time = 8
        self.assertEqual(age, 40)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=50)
        self.assertEqual(age, 50)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action("max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(
            decide_cache_action(response, age=50, shared=True).action, STORE_FRESH
        )
        self.assertEqual(
            decide_cache_action(response, age=50, shared=False).action, REVALIDATE
        )

    def test_no_store_takes_precedence(self) -> None:
        response = "max-age=600, no-store, no-cache, immutable, stale-while-revalidate=60"
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide_cache_action(response, age=0, shared=shared)
                self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action(
            "max-age=600", age=0, shared=False, request="no-store"
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(
            decide_cache_action("private, max-age=60", age=0, shared=True).action,
            BYPASS,
        )
        self.assertEqual(
            decide_cache_action("private, max-age=60", age=0, shared=False).action,
            STORE_FRESH,
        )

    def test_authorization_requires_explicit_permission_in_shared_cache(self) -> None:
        self.assertEqual(
            decide_cache_action(
                "max-age=60", age=0, shared=True, authorization=True
            ).action,
            BYPASS,
        )
        self.assertEqual(
            decide_cache_action(
                "public, max-age=60", age=0, shared=True, authorization=True
            ).action,
            STORE_FRESH,
        )

    def test_response_no_cache_revalidates(self) -> None:
        decision = decide_cache_action("no-cache, max-age=60", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        cases = {59: STORE_FRESH, 60: SERVE_STALE, 90: SERVE_STALE, 91: REVALIDATE}
        for age, expected in cases.items():
            with self.subTest(age=age):
                decision = decide_cache_action(response, age=age, shared=False)
                self.assertEqual(decision.action, expected)

    def test_must_revalidate_disables_stale_serving(self) -> None:
        decision = decide_cache_action(
            "max-age=60, stale-while-revalidate=30, must-revalidate",
            age=70,
            shared=False,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_proxy_revalidate_applies_only_to_shared_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(
            decide_cache_action(response, age=70, shared=True).action, REVALIDATE
        )
        self.assertEqual(
            decide_cache_action(response, age=70, shared=False).action, SERVE_STALE
        )

    def test_request_directives_force_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action(
                "max-age=600", age=10, shared=False, request="No-Cache"
            ).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action(
                "max-age=600", age=10, shared=False, request="max-age=5"
            ).action,
            REVALIDATE,
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        decision = decide_cache_action(
            "max-age=600, immutable", age=10, shared=False, request="no-cache"
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_accepts_parsed_cache_control(self) -> None:
        decision = decide_cache_action(CacheControl(max_age=5), age=1, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
