import unittest

from repo_ready.http_cache_validator_d26o7c_111 import (
    BYPASS,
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

NO_REQUEST = CacheControl()


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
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
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=5", "max-age=99, public"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.public)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+5", " ", "1e3", "²", '""'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_rejects_missing_argument(self) -> None:
        cc = parse_cache_control("stale-while-revalidate, no-store")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("stale-while-revalidate",))
        self.assertTrue(cc.no_store)

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('==,,"unterminated, max-age==3, \\')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(response, shared=False, expires=200, date=100), 0)
        decision = decide(NO_REQUEST, response, shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=soon")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, shared=False, age=30).action, STORE_FRESH)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-3"))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=300).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=300).action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_only_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_uses_age_header_and_resident_time(self) -> None:
        age = current_age(date=1000, request_time=1000, response_time=1002, now=1010, age_header="30")
        self.assertEqual(age, 32 + 8)

    def test_uses_apparent_age_when_larger(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            with self.subTest(header=header):
                age = current_age(date=1000, request_time=1000, response_time=1000, now=1005, age_header=header)
                self.assertEqual(age, 5)


class DecideTest(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, public, immutable, no-cache")
        decision = decide(NO_REQUEST, response, shared=False, age=0)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, shared=True, age=0).action, BYPASS)

    def test_private_bypasses_shared_but_not_private_cache(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=0).action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable_and_fresh(self) -> None:
        request = parse_cache_control("no-cache")
        mutable = parse_cache_control("max-age=60")
        immutable = parse_cache_control("max-age=60, immutable")
        self.assertEqual(decide(request, mutable, shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide(request, immutable, shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(decide(request, immutable, shared=False, age=90).action, REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self) -> None:
        request = parse_cache_control("max-age=5")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide(request, response, shared=False, age=5).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, shared=False, age=90).action, REVALIDATE)

    def test_decision_reports_lifetime_and_age(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=120")
        decision = decide(NO_REQUEST, response, shared=True, age=7)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (120, 7))

    def test_decisions_are_deterministic(self) -> None:
        request = parse_cache_control("max-age=100")
        response = parse_cache_control("public, max-age=60, stale-while-revalidate=10")
        decisions = {decide(request, response, shared=True, age=65) for _ in range(5)}
        self.assertEqual(len(decisions), 1)


if __name__ == "__main__":
    unittest.main()
