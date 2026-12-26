import unittest

from repo_ready.http_cache_validator_d26o8a_111 import (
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
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.errors, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_quoted_values(self) -> None:
        cc = parse_cache_control(['max-age="90"', 'private="Set-Cookie, X-Id"'])
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.private)
        self.assertEqual(cc.errors, ())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=5, x-ext")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_duplicate_directive_keeps_first(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=99")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(len(cc.errors), 1)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTestCase(unittest.TestCase):
    def test_malformed_age_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, frozenset({"max-age"}))
                self.assertEqual(len(cc.errors), 1)

    def test_age_directive_without_value_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, {"s-maxage", "stale-while-revalidate"})

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,=,==", "max-age==1", ",,,"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_forces_revalidation(self) -> None:
        cc = parse_cache_control("max-age=-60, stale-while-revalidate=100")
        decision = decide(cc, 0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_forces_revalidation_only_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=1.5")
        self.assertEqual(decide(cc, 10, shared=True).action, REVALIDATE)
        self.assertEqual(decide(cc, 10, shared=False).action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        response = parse_cache_control("max-age=60")
        request = parse_cache_control("max-age=-1")
        self.assertEqual(decide(response, 10, request=request).action, STORE_FRESH)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds(None))


class FreshnessTestCase(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(decide(cc, 300, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, 300, shared=False).action, REVALIDATE)

    def test_s_maxage_can_shorten_shared_lifetime(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=0")
        self.assertEqual(decide(cc, 1, shared=True).action, REVALIDATE)
        self.assertEqual(decide(cc, 1, shared=False).action, STORE_FRESH)

    def test_no_freshness_information_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl()), 0)
        self.assertEqual(decide(CacheControl(), 0).action, REVALIDATE)

    def test_current_age(self) -> None:
        self.assertEqual(
            current_age(request_time=100, response_time=102, now=150, date_value=95),
            55,
        )
        self.assertEqual(
            current_age(request_time=100, response_time=102, now=150, age_value="30"),
            80,
        )

    def test_current_age_ignores_malformed_age_header(self) -> None:
        for age_value in ("-5", "abc", "2.5"):
            with self.subTest(age_value=age_value):
                self.assertEqual(
                    current_age(
                        request_time=100,
                        response_time=100,
                        now=110,
                        age_value=age_value,
                    ),
                    10,
                )

    def test_current_age_never_negative_with_future_date(self) -> None:
        self.assertEqual(
            current_age(request_time=100, response_time=100, now=100, date_value=200),
            0,
        )


class DecisionTestCase(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, stale-while-revalidate=60, immutable, public"
        )
        self.assertEqual(decide(response, 0).action, BYPASS)
        self.assertEqual(decide(response, 0, shared=True).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("No-Store")
        decision = decide(response, 0, request=request)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "no-store")

    def test_private_response(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, 10, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, 10, shared=False).action, STORE_FRESH)

    def test_authorization_in_shared_cache(self) -> None:
        plain = parse_cache_control("max-age=60")
        public = parse_cache_control("public, max-age=60")
        self.assertEqual(decide(plain, 1, shared=True, authorization=True).action, BYPASS)
        self.assertEqual(
            decide(public, 1, shared=True, authorization=True).action, STORE_FRESH
        )
        self.assertEqual(decide(plain, 1, authorization=True).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(parse_cache_control("no-cache, max-age=600"), 0).action, REVALIDATE
        )
        self.assertEqual(
            decide(fresh, 0, request=parse_cache_control("no-cache")).action,
            REVALIDATE,
        )

    def test_fresh_boundary(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, 59).action, STORE_FRESH)
        self.assertEqual(decide(cc, 60).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 30).action, STORE_FRESH)
        self.assertEqual(decide(cc, 60).action, SERVE_STALE)
        self.assertEqual(decide(cc, 90).action, SERVE_STALE)
        self.assertEqual(decide(cc, 91).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100, stale-while-revalidate=20")
        self.assertEqual(decide(cc, 110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(cc, 110, shared=False).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        response = parse_cache_control("max-age=600, stale-while-revalidate=600")
        request = parse_cache_control("max-age=0")
        self.assertEqual(decide(response, 5, request=request).action, REVALIDATE)
        self.assertEqual(decide(response, 700, request=request).action, REVALIDATE)

    def test_immutable_ignores_request_max_age_while_fresh(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("max-age=0")
        self.assertEqual(decide(response, 5, request=request).action, STORE_FRESH)
        self.assertEqual(decide(response, 600, request=request).action, REVALIDATE)

    def test_decision_reports_inputs(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), 12)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 12)
        self.assertEqual(decision.reason, "fresh")


if __name__ == "__main__":
    unittest.main()
