import unittest

from repo_ready import http_cache_validator_d24e1_317 as hcv
from repo_ready.http_cache_validator_d24e1_317 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def action(request, response, *, shared=False, age=0, **kwargs) -> str:
    return decide_cache_action(request, response, shared=shared, age=age, **kwargs).action


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in hcv.__all__:
            self.assertTrue(hasattr(hcv, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParse(unittest.TestCase):
    def test_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, stale-while-revalidate=30, "
            "immutable, private, public, must-revalidate, proxy-revalidate"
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

    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, PUBLIC, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_header_lines(self) -> None:
        cc = parse_cache_control(["max-age=5", "private"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.private)

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_large_value_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(" 0 "), 0)
        for bad in (None, "", "-1", "1.5", "+3", "abc", "1e3", "²"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_directives_recorded(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value(self) -> None:
        self.assertEqual(parse_cache_control("max-age, s-maxage=").invalid, ("max-age", "s-maxage"))

    def test_unbalanced_quote_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-1", shared=False, expires=100, date=0), 0)
        self.assertEqual(action(None, "max-age=abc"), "revalidate")

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=False), 60)

    def test_malformed_stale_while_revalidate_not_served(self) -> None:
        self.assertEqual(action(None, "max-age=10, stale-while-revalidate=-5", age=12), "revalidate")

    def test_malformed_age_header_ignored(self) -> None:
        for bad in ("-3", "1.5", "abc"):
            self.assertEqual(current_age(request_time=0, response_time=0, now=10, age_value=bad), 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300)

    def test_s_maxage_ignored_in_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60", shared=False, expires=1000, date=0), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=True, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(None, shared=True, expires=900, date=1000), 0)

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=150, date_value=95, age_value=5
        )
        # apparent 7, corrected age value 5 + 2 = 7, resident 48
        self.assertEqual(age, 55)

    def test_age_header_dominates(self) -> None:
        age = current_age(request_time=0, response_time=1, now=11, age_value="30")
        self.assertEqual(age, 41)

    def test_clock_skew_never_negative(self) -> None:
        self.assertEqual(current_age(request_time=10, response_time=10, now=10, date_value=50), 0)


class TestDecide(unittest.TestCase):
    def test_fresh(self) -> None:
        decision = decide_cache_action(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_revalidates(self) -> None:
        self.assertEqual(action(None, "max-age=60", age=60), "revalidate")

    def test_s_maxage_override_changes_action(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(action(None, response, shared=True, age=50), "store_fresh")
        self.assertEqual(action(None, response, shared=False, age=50), "revalidate")

    def test_no_store_precedence(self) -> None:
        response = "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        self.assertEqual(action(None, response), "bypass")
        self.assertEqual(action("no-store", "max-age=600"), "bypass")
        self.assertEqual(action("NO-STORE", "public, s-maxage=600", shared=True), "bypass")

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(action(None, "private, max-age=60", shared=True), "bypass")
        self.assertEqual(action(None, "private, max-age=60", shared=False), "store_fresh")

    def test_response_no_cache(self) -> None:
        self.assertEqual(action(None, "no-cache, max-age=60"), "revalidate")

    def test_request_no_cache(self) -> None:
        self.assertEqual(action("no-cache", "max-age=60"), "revalidate")

    def test_immutable_ignores_request_no_cache(self) -> None:
        self.assertEqual(action("no-cache", "max-age=60, immutable"), "store_fresh")
        self.assertEqual(action("no-cache", "max-age=60, immutable", age=70), "revalidate")

    def test_request_max_age(self) -> None:
        self.assertEqual(action("max-age=5", "max-age=60", age=10), "revalidate")
        self.assertEqual(action("max-age=5", "max-age=60", age=3), "store_fresh")

    def test_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(None, response, age=30), "store_fresh")
        self.assertEqual(action(None, response, age=75), "serve_stale")
        self.assertEqual(action(None, response, age=90), "serve_stale")
        self.assertEqual(action(None, response, age=91), "revalidate")

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(action(None, response, age=70), "revalidate")

    def test_shared_cache_revalidation_directives(self) -> None:
        for response in (
            "max-age=60, stale-while-revalidate=30, proxy-revalidate",
            "max-age=60, s-maxage=60, stale-while-revalidate=30",
        ):
            self.assertEqual(action(None, response, shared=True, age=70), "revalidate", response)
            self.assertEqual(action(None, response, shared=False, age=70), "serve_stale", response)

    def test_accepts_parsed_cache_control(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(action(CacheControl(), response, age=1), "store_fresh")

    def test_deterministic(self) -> None:
        first = decide_cache_action("no-cache", "max-age=60", shared=True, age=5)
        second = decide_cache_action("no-cache", "max-age=60", shared=True, age=5)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
