import unittest

from repo_ready.http_cache_validator_d24a6_180 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTestCase(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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

    def test_missing_or_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('max-age="60", private="Set-Cookie, Vary", x-ext=1')
        self.assertEqual(cc, CacheControl(max_age=60, private=True))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedDirectiveTestCase(unittest.TestCase):
    def test_malformed_age_values_are_rejected(self) -> None:
        for header in (
            "max-age=-5",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=+5",
            'max-age="1 0"',
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds("4e2"))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_response_max_age_is_stale(self) -> None:
        decision = decide(None, "max-age=-1", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        decision = decide(None, "max-age=600, s-maxage=oops", age=5, shared=True)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_disallows_stale(self) -> None:
        decision = decide(None, "max-age=10, stale-while-revalidate=x", age=12, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=1.5", "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide('"", =, ==,max-age="', ',,"unterminated', age=3, shared=True)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessTestCase(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_drives_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(None, header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, header, age=120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_current_age(self) -> None:
        # apparent age 2, corrected Age 10 + delay 1, resident 30.
        self.assertEqual(current_age("10", 98, 99, 100, 130), 41)
        self.assertEqual(current_age(None, 95, 99, 100, 100), 5)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        self.assertEqual(current_age("-10", 100, 100, 100, 107), 7)
        self.assertEqual(current_age("ten", 100, 100, 100, 107), 7)


class DecideTestCase(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = "max-age=600, no-cache, immutable, stale-while-revalidate=60, no-store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(None, response, age=0, shared=shared).action, BYPASS)
        self.assertEqual(decide("no-store", "max-age=600", age=0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", age=0, shared=False).action, STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("no-cache", "max-age=60", age=0, shared=False).action, REVALIDATE)

    def test_fresh_and_expired_boundary(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(None, "max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_fresh_response(self) -> None:
        self.assertEqual(decide("max-age=10", "max-age=60", age=30, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=30", "max-age=60", age=30, shared=False).action, STORE_FRESH)

    def test_immutable_ignores_request_max_age_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide("max-age=0", response, age=30, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("max-age=0", response, age=600, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        decision = decide(None, response, age=90, shared=False)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 90))
        self.assertEqual(decide(None, response, age=91, shared=False).action, REVALIDATE)
        self.assertEqual(decide(None, response, age=30, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(None, response, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(None, response, age=110, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=5", "public, max-age=60, s-maxage=30", 20, True)
        self.assertEqual(decide(*args), decide(*args))


if __name__ == "__main__":
    unittest.main()
