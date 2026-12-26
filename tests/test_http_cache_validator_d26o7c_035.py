import unittest

from repo_ready.http_cache_validator_d26o7c_035 import (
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
                private=True,
                public=True,
                immutable=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="300", private="Set-Cookie, X-Foo", no-cache="a"')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedDirectiveTest(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "+5", "1e3", '"-3"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_argument_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-2, max-age=5")
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))
        self.assertEqual(cc.max_age, 5)

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        self.assertIsNone(parse_delta_seconds(-7))
        self.assertIsNone(parse_delta_seconds(True))
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("4 2"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide_cache_action(None, "max-age=abc", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_response_stale_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("s-maxage=-1, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide_cache_action(
            None, "max-age=10, stale-while-revalidate=1.5", age=11, shared=False
        )
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_drives_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide_cache_action(None, header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(None, header, age=120, shared=False).action, REVALIDATE)

    def test_s_maxage_zero_overrides_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date=95, age_header="3")
        # apparent age 7, corrected age 3 + 2 = 5, resident time 48
        self.assertEqual(age, 55)

    def test_defaults_and_malformed_age_header(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)
        age = current_age(request_time=100, response_time=100, now=130, age_header="-5")
        self.assertEqual(age, 30)

    def test_clock_skew_never_produces_negative_age(self) -> None:
        age = current_age(request_time=100, response_time=90, now=80, date=200)
        self.assertEqual(age, 0)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=59, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_response_at_lifetime_is_stale(self) -> None:
        self.assertEqual(decide_cache_action(None, "max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        headers = (
            "no-store, max-age=600, immutable, public",
            "max-age=600, stale-while-revalidate=60, NO-STORE",
            "no-store, no-cache",
        )
        for header in headers:
            for shared in (True, False):
                with self.subTest(header=header, shared=shared):
                    decision = decide_cache_action(None, header, age=0, shared=shared)
                    self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action("no-store", "max-age=600", age=0, shared=True)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "request has no-store")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_cache_action(None, header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide_cache_action(None, header, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide_cache_action(None, "no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        response = "max-age=600"
        self.assertEqual(decide_cache_action("no-cache", response, age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=10", response, age=11, shared=False).action, REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=10", response, age=10, shared=False).action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=-1", "max-age=600", age=100, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide_cache_action("no-cache", response, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_cache_action("no-cache", response, age=600, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(None, response, age=30, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(None, response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(None, response, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(None, response, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide_cache_action(None, response, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(None, response, age=110, shared=False).action, REVALIDATE)

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide_cache_action(None, response, age=70, shared=False).action, REVALIDATE)
        response = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide_cache_action(None, response, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide_cache_action(None, response, age=70, shared=False).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=5", "max-age=60, stale-while-revalidate=30")
        first = decide_cache_action(*args, age=70, shared=True)
        self.assertEqual(first, decide_cache_action(*args, age=70, shared=True))
        self.assertEqual(first.action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
