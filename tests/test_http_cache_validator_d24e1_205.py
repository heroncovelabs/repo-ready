import unittest

from repo_ready.http_cache_validator_d24e1_205 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "IMMUTABLE, Private, Public, Must-Revalidate, Proxy-Revalidate"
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
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Foo", private="Authorization"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_extensions_ignored(self) -> None:
        self.assertEqual(parse_cache_control('community="UCI", foo'), CacheControl())


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", " ", "１２", "+3", "0x10"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_age_directive_without_value_is_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, ("max-age",))

    def test_garbage_headers_do_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,=,=", "max-age==5", "\x00;;"):
            with self.subTest(header=header):
                parse_cache_control(header)
                decide(header, header, shared=True, current_age=0)

    def test_huge_delta_seconds_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 40), MAX_DELTA_SECONDS)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide(None, "max-age=-1", shared=False, current_age=0, expires=1000, date=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("s-maxage=1.5, max-age=600")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 600)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=-3", "max-age=60", shared=False, current_age=10)
        self.assertEqual(decision.action, STORE_FRESH)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(None, header, shared=True, current_age=120).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, current_age=120).action, REVALIDATE)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=10")
        self.assertEqual(compute_freshness_lifetime(cc, shared=False, expires=500, date=100), 10)

    def test_expires_fallback_and_no_lifetime(self) -> None:
        cc = CacheControl()
        self.assertEqual(compute_freshness_lifetime(cc, shared=True, expires=500, date=100), 400)
        self.assertEqual(compute_freshness_lifetime(cc, shared=True, expires=100, date=500), 0)
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = compute_current_age(age_header="30", date=90, request_time=98, response_time=100, now=150)
        # corrected_initial_age = max(10, 30 + 2) = 32; resident_time = 50
        self.assertEqual(age, 82)

    def test_apparent_age_dominates(self) -> None:
        age = compute_current_age(age_header=None, date=40, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 60)

    def test_malformed_age_header_and_clock_skew(self) -> None:
        age = compute_current_age(age_header="-7", date=200, request_time=100, response_time=100, now=105)
        self.assertEqual(age, 5)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, stale-while-revalidate=60, public"
        decision = decide(None, header, shared=True, current_age=0)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "response no-store")
        self.assertEqual(decide("No-Store", "max-age=600", shared=False, current_age=0).action, BYPASS)
        self.assertEqual(decide(None, "no-cache, NO-STORE", shared=False, current_age=0).action, BYPASS)

    def test_private_shared_vs_private_cache(self) -> None:
        header = "private, public, max-age=60"
        self.assertEqual(decide(None, header, shared=True, current_age=0).action, BYPASS)
        self.assertEqual(decide(None, header, shared=False, current_age=0).action, STORE_FRESH)

    def test_fresh_and_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", shared=False, current_age=59).action, STORE_FRESH)
        self.assertEqual(decide(None, "max-age=60", shared=False, current_age=60).action, REVALIDATE)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=600", shared=False, current_age=0).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=600", shared=False, current_age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=10", "max-age=600", shared=False, current_age=20).action, REVALIDATE)
        self.assertEqual(decide("max-age=30", "max-age=600", shared=False, current_age=20).action, STORE_FRESH)

    def test_immutable_skips_request_revalidation_while_fresh(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", header, shared=False, current_age=10).action, STORE_FRESH)
        self.assertEqual(decide("no-cache", header, shared=False, current_age=700).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, current_age=30).action, STORE_FRESH)
        decision = decide(None, header, shared=False, current_age=75)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 75))
        self.assertEqual(decide(None, header, shared=False, current_age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(None, header, shared=True, current_age=110).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, current_age=110).action, REVALIDATE)

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(None, header, shared=False, current_age=70).action, REVALIDATE)
        proxy = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(None, proxy, shared=True, current_age=70).action, REVALIDATE)
        self.assertEqual(decide(None, proxy, shared=False, current_age=70).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=5", "Max-Age=60, S-MaxAge=90, stale-while-revalidate=10")
        first = decide(*args, shared=True, current_age=95)
        self.assertEqual(first, decide(*args, shared=True, current_age=95))


if __name__ == "__main__":
    unittest.main()
