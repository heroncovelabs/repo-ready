import unittest

from repo_ready.http_cache_validator_d25o2_099 import (
    DELTA_SECONDS_CAP,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=60, s-maxage=120, stale-while-revalidate=30, "
            "immutable, no-cache, no-store, must-revalidate, proxy-revalidate"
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
                public=True,
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, PRIVATE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_may_contain_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, DELTA_SECONDS_CAP)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=3")
        self.assertEqual(cc, CacheControl(max_age=3))


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=10s",
            "max-age=1 0",
            'max-age="-5"',
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_directives_do_not_hide_valid_ones(self) -> None:
        cc = parse_cache_control(
            "s-maxage=-3, stale-while-revalidate=x, max-age=40, public"
        )
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.max_age, 40)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,=,==", "max-age==5", "\x00,;"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(7), 7)
        self.assertEqual(parse_delta_seconds(" 8 "), 8)
        self.assertIsNone(parse_delta_seconds(-1))
        self.assertIsNone(parse_delta_seconds(True))
        self.assertIsNone(parse_delta_seconds(2.0))
        self.assertIsNone(parse_delta_seconds("+3"))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_response_max_age_is_stale(self) -> None:
        decision = decide_cache_action(None, "max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=x", "max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, "store_fresh")


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_can_shorten_lifetime(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_makes_shared_lifetime_zero(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_no_explicit_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_added_to_apparent_age(self) -> None:
        age = current_age(
            date_value=1000, request_time=1000, response_time=1000, now=1100
        )
        self.assertEqual(age, 100)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(
            age_header="30",
            date_value=1000,
            request_time=1000,
            response_time=1002,
            now=1010,
        )
        # corrected_initial_age = max(2, 30 + 2) = 32; resident_time = 8
        self.assertEqual(age, 40)

    def test_apparent_age_used_when_larger(self) -> None:
        age = current_age(
            age_header=5, date_value=900, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "1.5", None):
            with self.subTest(header=header):
                age = current_age(
                    age_header=header,
                    date_value=1000,
                    request_time=1000,
                    response_time=1000,
                    now=1020,
                )
                self.assertEqual(age, 20)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(
            date_value=2000, request_time=1000, response_time=1000, now=1000
        )
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=60, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(
            decide_cache_action(None, response, age=50, shared=True).action,
            "store_fresh",
        )
        self.assertEqual(
            decide_cache_action(None, response, age=50, shared=False).action,
            "revalidate",
        )

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=3600, immutable, public"),
            ("no-store", "max-age=3600"),
            (None, "No-Store, stale-while-revalidate=60, no-cache"),
        ):
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    decision = decide_cache_action(
                        request, response, age=0, shared=shared
                    )
                    self.assertEqual(decision.action, "bypass")

    def test_private_response(self) -> None:
        response = "private, max-age=60"
        self.assertEqual(
            decide_cache_action(None, response, age=0, shared=True).action, "bypass"
        )
        self.assertEqual(
            decide_cache_action(None, response, age=0, shared=False).action,
            "store_fresh",
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action(None, "no-cache, max-age=60", age=0, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("no-cache", "max-age=60", age=0, shared=False).action,
            "revalidate",
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=5", "max-age=60", age=10, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=20", "max-age=60", age=10, shared=False).action,
            "store_fresh",
        )

    def test_immutable_ignores_request_max_age_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(
            decide_cache_action("max-age=0", response, age=10, shared=False).action,
            "store_fresh",
        )
        self.assertEqual(
            decide_cache_action("no-cache", response, age=10, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action(None, response, age=600, shared=False).action,
            "revalidate",
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        expected = {59: "store_fresh", 60: "serve_stale", 90: "serve_stale", 91: "revalidate"}
        for age, action in expected.items():
            with self.subTest(age=age):
                decision = decide_cache_action(None, response, age=age, shared=False)
                self.assertEqual(decision.action, action)

    def test_request_max_age_refuses_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        decision = decide_cache_action("max-age=65", response, age=70, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        cases = (
            ("max-age=60, stale-while-revalidate=30, must-revalidate", False),
            ("max-age=60, stale-while-revalidate=30, proxy-revalidate", True),
            ("s-maxage=60, stale-while-revalidate=30", True),
        )
        for response, shared in cases:
            with self.subTest(response=response):
                decision = decide_cache_action(None, response, age=70, shared=shared)
                self.assertEqual(decision.action, "revalidate")
        decision = decide_cache_action(
            None, "max-age=60, stale-while-revalidate=30, proxy-revalidate",
            age=70, shared=False,
        )
        self.assertEqual(decision.action, "serve_stale")

    def test_accepts_parsed_cache_control(self) -> None:
        decision = decide_cache_action(
            CacheControl(), CacheControl(max_age=10), age=1, shared=True
        )
        self.assertEqual(decision.action, "store_fresh")

    def test_negative_age_clamped(self) -> None:
        decision = decide_cache_action(None, "max-age=10", age=-5, shared=False)
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, "store_fresh")

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, stale-while-revalidate=30")
        first = decide_cache_action(*args, age=75, shared=True)
        for _ in range(3):
            self.assertEqual(decide_cache_action(*args, age=75, shared=True), first)


if __name__ == "__main__":
    unittest.main()
