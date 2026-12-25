import unittest

from repo_ready.http_cache_validator_d25o1_179 import (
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
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_multiple_field_lines_are_combined(self) -> None:
        cc = parse_cache_control(["public", "max-age=10"])
        self.assertTrue(cc.public)
        self.assertEqual(cc.max_age, 10)

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            'max-age="-5"',
            "max-age=1 0",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_directives_do_not_hide_valid_ones(self) -> None:
        cc = parse_cache_control("s-maxage=x, stale-while-revalidate=-3, public")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide_cache_action("max-age=-60", shared=False, age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=1e3")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_swr_does_not_allow_stale(self) -> None:
        decision = decide_cache_action(
            "max-age=10, stale-while-revalidate=abc", shared=False, age=15
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_parse_delta_seconds_rejects_bad_types(self) -> None:
        for value in (None, True, -1, 1.5, "", " ", "+5", object()):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds(7), 7)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(
            freshness_lifetime(parse_cache_control("s-maxage=300"), shared=False), 0
        )

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(now=1050, response_time=1000), 50)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(
            now=1100, request_time=995, response_time=1000, date=1000, age="20"
        )
        self.assertEqual(age, 20 + 5 + 100)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(now=1000, response_time=1000, date=970, age=10)
        self.assertEqual(age, 30)

    def test_malformed_age_header_is_ignored(self) -> None:
        for bad in ("-5", "abc", "1.5"):
            with self.subTest(age=bad):
                self.assertEqual(
                    current_age(now=1010, response_time=1000, age=bad), 10
                )


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action("max-age=60", shared=True, age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_without_window_revalidates(self) -> None:
        decision = decide_cache_action("max-age=60", shared=True, age=60)
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(
            decide_cache_action(header, shared=True, age=50).action, STORE_FRESH
        )
        self.assertEqual(
            decide_cache_action(header, shared=False, age=50).action, REVALIDATE
        )

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=600, immutable",
            "max-age=600, no-cache, NO-STORE",
            "public, s-maxage=600, stale-while-revalidate=60, no-store",
        ):
            for shared in (True, False):
                with self.subTest(header=header, shared=shared):
                    decision = decide_cache_action(header, shared=shared, age=0)
                    self.assertEqual(decision.action, BYPASS)
                    self.assertEqual(decision.reason, "response no-store")

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action(
            "max-age=600", "no-store", shared=False, age=0
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_response_shared_vs_private_cache(self) -> None:
        header = "private, max-age=600"
        self.assertEqual(decide_cache_action(header, shared=True, age=0).action, BYPASS)
        self.assertEqual(
            decide_cache_action(header, shared=False, age=0).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide_cache_action("no-cache, max-age=600", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            decide_cache_action(header, shared=True, age=59).action, STORE_FRESH
        )
        self.assertEqual(
            decide_cache_action(header, shared=True, age=60).action, SERVE_STALE
        )
        self.assertEqual(
            decide_cache_action(header, shared=True, age=89).action, SERVE_STALE
        )
        self.assertEqual(
            decide_cache_action(header, shared=True, age=90).action, REVALIDATE
        )

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(
            decide_cache_action(header, shared=False, age=70).action, REVALIDATE
        )

    def test_proxy_revalidate_only_applies_to_shared_caches(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(
            decide_cache_action(header, shared=True, age=70).action, REVALIDATE
        )
        self.assertEqual(
            decide_cache_action(header, shared=False, age=70).action, SERVE_STALE
        )

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "No-Cache", shared=True, age=0).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=10", shared=True, age=20).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=10", shared=True, age=5).action,
            STORE_FRESH,
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(
            decide_cache_action(header, "no-cache", shared=False, age=10).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide_cache_action(header, "no-cache", shared=False, age=700).action,
            REVALIDATE,
        )

    def test_accepts_parsed_cache_control(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide_cache_action(cc, shared=False, age=1).action, STORE_FRESH)

    def test_negative_age_is_clamped(self) -> None:
        decision = decide_cache_action("max-age=60", shared=False, age=-10)
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        args = ("s-maxage=30, stale-while-revalidate=10", "max-age=100")
        first = decide_cache_action(*args, shared=True, age=35)
        self.assertEqual(first, decide_cache_action(*args, shared=True, age=35))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
