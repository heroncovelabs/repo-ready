import unittest

from repo_ready.http_cache_validator_d25o6b_123 import (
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
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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
        cc = parse_cache_control("MAX-AGE=10, No-Store, S-MaxAge=5, PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_accepts_quoted_arguments_and_whitespace(self) -> None:
        cc = parse_cache_control(' max-age = "42" ,private="Set-Cookie, X-Id"')
        self.assertEqual(cc.max_age, 42)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_value_is_rejected(self) -> None:
        for header in ("max-age", "max-age=", 'max-age=""', "max-age=+5"):
            with self.subTest(header=header):
                self.assertEqual(parse_cache_control(header).invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="5', "=5", '"\\', "no-store,,=,=,", "\x00;;"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)
                self.assertIsInstance(decide_cache_action(header).action, str)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide_cache_action("max-age=ten", age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_directive_does_not_hide_valid_ones(self) -> None:
        cc = parse_cache_control("max-age=-5, no-store")
        self.assertTrue(cc.no_store)
        self.assertEqual(decide_cache_action("max-age=-5, no-store").action, BYPASS)

    def test_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(7), 7)
        self.assertEqual(parse_delta_seconds("9" * 30), MAX_DELTA_SECONDS)
        for bad in (-1, "-1", "1e3", " ", None, True, 1.5):
            with self.subTest(value=bad):
                self.assertIsNone(parse_delta_seconds(bad))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires_lifetime=30), 30)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires_lifetime=-5), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=10")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires_lifetime=99), 10)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=110, age_header="5", date_value=99
        )
        # corrected_initial_age = max(102 - 99, 5 + 2) = 7; resident = 8
        self.assertEqual(age, 15)

    def test_apparent_age_can_dominate(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date_value=40)
        self.assertEqual(age, 60)

    def test_invalid_age_header_is_ignored(self) -> None:
        age = current_age(
            request_time=0, response_time=0, now=10, age_header="-30"
        )
        self.assertEqual(age, 10)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(request_time=50, response_time=40, now=30, date_value=90)
        self.assertEqual(age, 0)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", age=60).action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide_cache_action(header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("max-age=600, immutable, no-store", None),
            ("max-age=600, stale-while-revalidate=60, no-store, no-cache", None),
            ("max-age=600, public", "no-store"),
        ):
            with self.subTest(response=response, request=request):
                decision = decide_cache_action(response, request, shared=True, age=1)
                self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_cache_action(header, shared=True).action, BYPASS)
        self.assertEqual(decide_cache_action(header, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide_cache_action("no-cache, max-age=60").action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", "no-cache").action, REVALIDATE)
        self.assertEqual(
            decide_cache_action("max-age=60, immutable", "No-Cache").action, STORE_FRESH
        )
        self.assertEqual(
            decide_cache_action("max-age=60, immutable", "no-cache", age=61).action,
            REVALIDATE,
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(decide_cache_action("max-age=60", "max-age=5", age=6).action, REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=60", "max-age=5", age=5).action, STORE_FRESH)
        self.assertEqual(decide_cache_action("max-age=60", "max-age=-1", age=6).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=59).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, age=60).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=89).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        cases = (
            ("max-age=60, stale-while-revalidate=30, must-revalidate", False),
            ("max-age=60, stale-while-revalidate=30, proxy-revalidate", True),
            ("s-maxage=60, stale-while-revalidate=30", True),
            ("max-age=60, stale-while-revalidate=30, no-cache", False),
        )
        for header, shared in cases:
            with self.subTest(header=header):
                decision = decide_cache_action(header, shared=shared, age=70)
                self.assertEqual(decision.action, REVALIDATE)

    def test_proxy_revalidate_allows_private_cache_to_serve_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide_cache_action(header, shared=False, age=70).action, SERVE_STALE)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        header = "max-age=60, stale-while-revalidate=-30"
        self.assertEqual(decide_cache_action(header, age=70).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        first = decide_cache_action(header, shared=True, age=75)
        self.assertEqual(first, decide_cache_action(header, shared=True, age=75))


if __name__ == "__main__":
    unittest.main()
