import unittest

from repo_ready.http_cache_validator_d25o4_147 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def decide(request: str, response: str, *, age: int, shared: bool = False) -> str:
    return decide_cache_action(
        parse_cache_control(request),
        parse_cache_control(response),
        age=age,
        shared=shared,
    ).action


class TestParseCacheControl(unittest.TestCase):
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

    def test_multiple_header_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "public, max-age=99"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", no-cache="X-Id"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, x-custom=1, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_huge_values_are_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 40), MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_ages_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.no_store)

    def test_missing_or_empty_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=, stale-while-revalidate=\"\"")
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_delta_seconds_rejects_garbage(self) -> None:
        for value in (None, "", "-5", "+5", "1e3", "0x10", " 12 34", '"7', "٣"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age="unterminated, ,,=, ===, "no-store"')
        self.assertIn("max-age", cc.invalid)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-60")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(decide("", "max-age=-60", age=0), "revalidate")

    def test_malformed_s_maxage_makes_response_stale_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=ten")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(decide("", "max-age=60, s-maxage=600", age=300, shared=True), "store_fresh")
        self.assertEqual(decide("", "max-age=60, s-maxage=600", age=300), "revalidate")

    def test_no_explicit_lifetime_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        age = current_age(
            date_value=1000, request_time=1008, response_time=1010, now=1100, age_value=5
        )
        # apparent 10, corrected age value 5 + 2 = 7 -> initial 10, resident 90.
        self.assertEqual(age, 100)

    def test_current_age_ignores_clock_skew(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_actions_are_known(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_fresh_response_is_served(self) -> None:
        decision = decide_cache_action(
            CacheControl(), parse_cache_control("max-age=60"), age=10, shared=False
        )
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide("", "max-age=60", age=60), "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        everything = "max-age=600, immutable, public, stale-while-revalidate=600"
        self.assertEqual(decide("", everything + ", no-store", age=0), "bypass")
        self.assertEqual(decide("", "no-cache, no-store", age=0), "bypass")
        self.assertEqual(decide("no-store", everything, age=0, shared=True), "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("", "private, max-age=60", age=0, shared=True), "bypass")
        self.assertEqual(decide("", "private, max-age=60", age=0), "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("", "no-cache, max-age=600", age=0), "revalidate")
        self.assertEqual(decide("no-cache", "max-age=600", age=0), "revalidate")

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=5", "max-age=600", age=10), "revalidate")
        self.assertEqual(decide("max-age=10", "max-age=600", age=10), "store_fresh")

    def test_immutable_fresh_response_skips_request_revalidation(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=600, immutable", age=10), "store_fresh")
        self.assertEqual(decide("no-cache", "max-age=600, immutable", age=700), "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("", response, age=59), "store_fresh")
        self.assertEqual(decide("", response, age=60), "serve_stale")
        self.assertEqual(decide("", response, age=90), "serve_stale")
        self.assertEqual(decide("", response, age=91), "revalidate")

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, no-cache"
        self.assertEqual(decide("", response, age=70), "revalidate")

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide("", response, age=110, shared=True), "serve_stale")
        self.assertEqual(decide("", response, age=110), "revalidate")


if __name__ == "__main__":
    unittest.main()
