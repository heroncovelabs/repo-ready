import unittest

from repo_ready.http_cache_validator_d26o8b_135 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


def action(response, *, age, shared, request=None):
    return decide_cache_action(
        response, age=age, shared=shared, request_header=request
    ).action


class TestParsing(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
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

    def test_quoted_values_and_whitespace(self) -> None:
        cc = parse_cache_control(
            'private="Set-Cookie, X-Token" ,  max-age = "45" ,must-revalidate'
        )
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.invalid, ())

    def test_first_duplicate_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, x-custom=1, max-age=99")
        self.assertEqual(cc.max_age, 10)

    def test_huge_value_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", '"-5"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbled_header_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age=5 junk, "oops, =, no-store, ===')
        self.assertTrue(cc.no_store)
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        self.assertEqual(
            action("max-age=-60", age=0, shared=False), CacheAction.REVALIDATE
        )
        self.assertEqual(
            action("max-age=abc", age=0, shared=True), CacheAction.REVALIDATE
        )

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        header = "max-age=600, s-maxage=1.5"
        self.assertEqual(action(header, age=10, shared=True), CacheAction.REVALIDATE)
        self.assertEqual(
            action(header, age=10, shared=False), CacheAction.STORE_FRESH
        )

    def test_malformed_swr_does_not_allow_stale(self) -> None:
        self.assertEqual(
            action("max-age=10, stale-while-revalidate=x", age=15, shared=False),
            CacheAction.REVALIDATE,
        )

    def test_malformed_request_max_age_is_ignored(self) -> None:
        self.assertEqual(
            action("max-age=60", age=30, shared=False, request="max-age=-1"),
            CacheAction.STORE_FRESH,
        )

    def test_negative_age_argument_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide_cache_action("max-age=60", age=-1, shared=False)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        # apparent age 5, corrected Age value 10 + 2, resident time 30.
        age = current_age(
            request_time=998, response_time=1000, now=1030, date=995, age_header="10"
        )
        self.assertEqual(age, 42)

    def test_apparent_age_dominates_and_clock_skew_is_clamped(self) -> None:
        self.assertEqual(
            current_age(request_time=1000, response_time=1000, now=1000, date=900),
            100,
        )
        self.assertEqual(
            current_age(request_time=1000, response_time=1000, now=1005, date=2000),
            5,
        )

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            with self.subTest(header=header):
                self.assertEqual(
                    current_age(
                        request_time=0, response_time=0, now=7, age_header=header
                    ),
                    7,
                )


class TestDecisions(unittest.TestCase):
    def test_s_maxage_override(self) -> None:
        header = "max-age=60, s-maxage=300"
        shared = decide_cache_action(header, age=120, shared=True)
        self.assertEqual(shared.action, CacheAction.STORE_FRESH)
        self.assertEqual(shared.freshness_lifetime, 300)
        self.assertEqual(shared.current_age, 120)
        private = decide_cache_action(header, age=120, shared=False)
        self.assertEqual(private.action, CacheAction.REVALIDATE)
        self.assertEqual(private.freshness_lifetime, 60)

    def test_s_maxage_implies_proxy_revalidate_for_shared(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=600"
        self.assertEqual(action(header, age=90, shared=True), CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=3600",
            "max-age=3600, public, immutable, NO-STORE",
            "no-store, no-cache, stale-while-revalidate=60",
        ):
            for shared in (True, False):
                with self.subTest(header=header, shared=shared):
                    self.assertEqual(
                        action(header, age=0, shared=shared), CacheAction.BYPASS
                    )

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(
            action("max-age=3600", age=0, shared=False, request="No-Store"),
            CacheAction.BYPASS,
        )

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(action(header, age=0, shared=True), CacheAction.BYPASS)
        self.assertEqual(action(header, age=0, shared=False), CacheAction.STORE_FRESH)

    def test_no_cache_response_revalidates(self) -> None:
        self.assertEqual(
            action("no-cache, max-age=3600", age=0, shared=False),
            CacheAction.REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(header, age=59, shared=False), CacheAction.STORE_FRESH)
        self.assertEqual(action(header, age=60, shared=False), CacheAction.SERVE_STALE)
        self.assertEqual(action(header, age=89, shared=True), CacheAction.SERVE_STALE)
        self.assertEqual(action(header, age=90, shared=False), CacheAction.REVALIDATE)

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(action(header, age=70, shared=False), CacheAction.REVALIDATE)
        proxy = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(action(proxy, age=70, shared=True), CacheAction.REVALIDATE)
        self.assertEqual(action(proxy, age=70, shared=False), CacheAction.SERVE_STALE)

    def test_request_no_cache_and_immutable(self) -> None:
        self.assertEqual(
            action("max-age=60", age=10, shared=False, request="no-cache"),
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            action("max-age=60, immutable", age=10, shared=False, request="no-cache"),
            CacheAction.STORE_FRESH,
        )
        self.assertEqual(
            action("max-age=60, immutable", age=61, shared=False, request="no-cache"),
            CacheAction.REVALIDATE,
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(
            action("max-age=600", age=120, shared=False, request="max-age=60"),
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            action("max-age=600", age=30, shared=False, request="MAX-AGE=60"),
            CacheAction.STORE_FRESH,
        )

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        first = decide_cache_action(*args, age=75, shared=True)
        self.assertEqual(first, decide_cache_action(*args, age=75, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate")


if __name__ == "__main__":
    unittest.main()
