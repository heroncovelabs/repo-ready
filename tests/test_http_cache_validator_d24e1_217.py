import unittest

from repo_ready.http_cache_validator_d24e1_217 import (
    DELTA_SECONDS_CAP,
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
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public, "
            "Must-Revalidate, Proxy-Revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                must_revalidate=True,
                proxy_revalidate=True,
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

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="60", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(
            parse_cache_control("community=UCI, max-age=5"), CacheControl(max_age=5)
        )

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, DELTA_SECONDS_CAP)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", " ", '"-3"', "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_age_directive_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('==, "unterminated, max-age=5')
        self.assertIsInstance(cc, CacheControl)

    def test_invalid_max_age_is_treated_as_stale(self) -> None:
        decision = decide_cache_action("max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_invalid_s_maxage_is_stale_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("s-maxage=abc, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_stale_while_revalidate_gives_no_stale_window(self) -> None:
        decision = decide_cache_action(
            "max-age=10, stale-while-revalidate=1.5", age=11, shared=False
        )
        self.assertEqual(decision.action, "revalidate")

    def test_invalid_request_max_age_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=60", "max-age=-1", age=30, shared=False)
        self.assertEqual(decision.action, "store_fresh")

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("042"), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-0"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_drives_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(
            decide_cache_action(header, age=120, shared=True).action, "store_fresh"
        )
        self.assertEqual(
            decide_cache_action(header, age=120, shared=False).action, "revalidate"
        )

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(public=True), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1100,
            date_value=990,
            age_header="5",
        )
        # apparent_age = 12, corrected_age_value = 5 + 2 = 7, resident = 98.
        self.assertEqual(age, 110)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(
            request_time=1000, response_time=1001, now=1001, age_header="50"
        )
        self.assertEqual(age, 51)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            with self.subTest(header=header):
                age = current_age(
                    request_time=1000, response_time=1000, now=1010, age_header=header
                )
                self.assertEqual(age, 10)

    def test_clock_skew_never_gives_negative_age(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=900, date_value=2000
        )
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_cache_action("public, max-age=60", age=10, shared=True)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=60", age=60, shared=False).action, "revalidate"
        )

    def test_no_store_takes_precedence(self) -> None:
        for response in (
            "no-store, max-age=600, immutable",
            "max-age=600, stale-while-revalidate=60, NO-STORE",
            "no-store, no-cache",
        ):
            for shared in (True, False):
                with self.subTest(response=response, shared=shared):
                    decision = decide_cache_action(response, age=0, shared=shared)
                    self.assertEqual(decision.action, "bypass")

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action("max-age=600", "no-store", age=0, shared=False)
        self.assertEqual(decision.action, "bypass")

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(
            decide_cache_action("private, max-age=60", age=0, shared=True).action,
            "bypass",
        )
        self.assertEqual(
            decide_cache_action("private, max-age=60", age=0, shared=False).action,
            "store_fresh",
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action("no-cache, max-age=60", age=0, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=60", "no-cache", age=0, shared=False).action,
            "revalidate",
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            decide_cache_action(header, age=59, shared=False).action, "store_fresh"
        )
        self.assertEqual(
            decide_cache_action(header, age=75, shared=False).action, "serve_stale"
        )
        self.assertEqual(
            decide_cache_action(header, age=90, shared=True).action, "serve_stale"
        )
        self.assertEqual(
            decide_cache_action(header, age=91, shared=False).action, "revalidate"
        )

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(
            decide_cache_action(header, age=70, shared=False).action, "revalidate"
        )

    def test_s_maxage_implies_proxy_revalidate_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(
            decide_cache_action(header, age=70, shared=True).action, "revalidate"
        )
        self.assertEqual(
            decide_cache_action(
                "max-age=60, proxy-revalidate, stale-while-revalidate=30",
                age=70,
                shared=False,
            ).action,
            "serve_stale",
        )

    def test_request_max_age_limits_accepted_age(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=30", age=60, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=90", age=60, shared=False).action,
            "store_fresh",
        )

    def test_immutable_fresh_response_ignores_request_max_age(self) -> None:
        response = "max-age=31536000, immutable"
        self.assertEqual(
            decide_cache_action(response, "max-age=0", age=60, shared=False).action,
            "store_fresh",
        )
        self.assertEqual(
            decide_cache_action(response, "no-cache", age=60, shared=False).action,
            "revalidate",
        )

    def test_accepts_parsed_cache_control(self) -> None:
        response = parse_cache_control("max-age=60")
        request = parse_cache_control("max-age=120")
        decision = decide_cache_action(response, request, age=5, shared=True)
        self.assertEqual(decision.action, "store_fresh")


if __name__ == "__main__":
    unittest.main()
