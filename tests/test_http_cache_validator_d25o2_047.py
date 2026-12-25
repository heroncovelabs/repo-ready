import unittest

from repo_ready.http_cache_validator_d25o2_047 import (
    BYPASS,
    DELTA_SECONDS_MAX,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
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
        self.assertEqual(cc.invalid, frozenset())

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_name_lists(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, X-Foo", public')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20, x-custom=1")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, DELTA_SECONDS_MAX)

    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", " ", "\"-5\"", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, public")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.invalid)
                self.assertTrue(cc.public)

    def test_seconds_directive_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, frozenset({"s-maxage", "stale-while-revalidate"}))

    def test_parse_age_header(self) -> None:
        self.assertEqual(parse_age_header("42"), 42)
        self.assertIsNone(parse_age_header("-1"))
        self.assertIsNone(parse_age_header("4.2"))
        self.assertIsNone(parse_age_header(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires_delta=50), 50)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires_delta=-5), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_invalid_freshness_information_is_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires_delta=100), 0)
        cc = parse_cache_control("s-maxage=-1, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1010,
            date_value=995,
            age_value=3,
        )
        # apparent 7, corrected age value 3 + 2 = 5, initial 7, resident 8.
        self.assertEqual(age, 15)

    def test_defaults_without_date_or_age(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=1, now=11), 11)

    def test_clock_skew_never_goes_negative(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date_value=200)
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide_cache_action(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, stale-while-revalidate=60", None),
            ("max-age=600, no-cache, NO-STORE", None),
            ("max-age=600, immutable", "no-store"),
        ):
            with self.subTest(response=response, request=request):
                decision = decide_cache_action(
                    response, age=0, shared=True, request_header=request
                )
                self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_only_shared_cache(self) -> None:
        self.assertEqual(decide_cache_action("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(
            decide_cache_action("private, max-age=60", age=0, shared=False).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates(self) -> None:
        decision = decide_cache_action("no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide_cache_action(header, age=70, shared=False).action, REVALIDATE)
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=70, shared=True).action, REVALIDATE)

    def test_request_directives(self) -> None:
        header = "max-age=600"
        self.assertEqual(
            decide_cache_action(header, age=10, shared=False, request_header="no-cache").action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action(header, age=10, shared=False, request_header="max-age=5").action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action(header, age=10, shared=False, request_header="max-age=-5").action,
            STORE_FRESH,
        )

    def test_immutable_fresh_ignores_request_no_cache(self) -> None:
        decision = decide_cache_action(
            "max-age=600, immutable", age=10, shared=False, request_header="no-cache"
        )
        self.assertEqual(decision.action, STORE_FRESH)
        stale = decide_cache_action("max-age=600, immutable", age=700, shared=False)
        self.assertEqual(stale.action, REVALIDATE)

    def test_malformed_headers_do_not_crash(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", 's-maxage="', "=,=,", "max-age==3", "\x00"):
            with self.subTest(header=header):
                decision = decide_cache_action(header, age=0, shared=True)
                self.assertEqual(decision.action, REVALIDATE)
                self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=10, stale-while-revalidate=1.5", age=15, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_expires_delta_used_without_max_age(self) -> None:
        decision = decide_cache_action("public", age=10, shared=True, expires_delta=30)
        self.assertEqual(decision.action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
