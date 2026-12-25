import unittest

from repo_ready.http_cache_validator_d24e1_305 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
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
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "public, max-age=99"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_huge_value_is_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, 2**31)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_ages_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", "+3", '"-1"', "١٢"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_argument_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('==,"unterminated, max-age=1')
        self.assertIsInstance(cc, CacheControl)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-1", shared=False), 0)
        decision = decide("max-age=abc", shared=False, current_age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_invalid_s_maxage_makes_shared_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=False), 60)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age_header="-7")
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(header, shared=True), 300)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        self.assertEqual(
            freshness_lifetime("max-age=10", shared=False, date=0, expires=500), 10
        )

    def test_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=True, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(None, shared=True, date=100, expires=50), 0)

    def test_no_explicit_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=42), 42)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=110, date=101, age_header="5"
        )
        # corrected_age_value = 5 + 2 beats apparent_age = 1; resident = 8.
        self.assertEqual(age, 15)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=70)
        self.assertEqual(age, 30)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", shared=False, current_age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, shared=True, current_age=50).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, current_age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, immutable, stale-while-revalidate=60"
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(response, shared=shared, current_age=0)
                self.assertEqual(decision.action, BYPASS)
        decision = decide(
            "max-age=600", request="NO-STORE, no-cache", shared=False, current_age=0
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, current_age=0).action, BYPASS)
        self.assertEqual(
            decide("private, max-age=60", shared=False, current_age=0).action, STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", shared=False, current_age=0).action, REVALIDATE)
        self.assertEqual(
            decide("max-age=60", request="no-cache", shared=False, current_age=0).action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, current_age=59).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, current_age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, current_age=90).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, current_age=91).action, REVALIDATE)

    def test_stale_while_revalidate_respects_request_max_age(self) -> None:
        decision = decide(
            "max-age=60, stale-while-revalidate=30",
            request="max-age=0",
            shared=False,
            current_age=70,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age_exceeded(self) -> None:
        decision = decide("max-age=600", request="max-age=30", shared=False, current_age=31)
        self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_ignores_reload_max_age_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(
            decide(response, request="max-age=0", shared=False, current_age=100).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide(response, request="no-cache", shared=False, current_age=100).action,
            REVALIDATE,
        )
        self.assertEqual(decide(response, shared=False, current_age=600).action, REVALIDATE)

    def test_accepts_parsed_cache_control(self) -> None:
        decision = decide(CacheControl(max_age=5), shared=True, current_age=1)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        args = {"shared": True, "current_age": 20}
        first = decide("s-maxage=10, stale-while-revalidate=15", **args)
        second = decide("s-maxage=10, stale-while-revalidate=15", **args)
        self.assertEqual(first, second)
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
