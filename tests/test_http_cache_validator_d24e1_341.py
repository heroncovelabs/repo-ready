import unittest

from repo_ready.http_cache_validator_d24e1_341 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


def action(response: str, age: int, request: str | None = None, *, shared: bool = False) -> CacheAction:
    return decide_cache_action(
        parse_cache_control(response),
        age,
        request=parse_cache_control(request),
        shared=shared,
    ).action


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, "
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
                private=True,
                public=True,
                immutable=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "public"])
        self.assertEqual(cc, CacheControl(max_age=10, public=True))

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="60", private="Set-Cookie, X-Foo", no-cache="X-Bar"')
        self.assertEqual(cc, CacheControl(max_age=60, private=True, no_cache=True))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, max-age=1, baz"), CacheControl(max_age=1))

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_recorded_not_raised(self) -> None:
        for value in ("-1", "abc", "1.5", "+5", "", "60 junk", '"-3"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_directive_without_required_value(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-10")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"', "=", "==,,=", 'max-age="unterminated', ",=60", "\x00\xff"):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc), 0)
        self.assertEqual(action("max-age=-1", 0), CacheAction.REVALIDATE)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        self.assertEqual(action("max-age=60, s-maxage=x", 10, shared=True), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=60, s-maxage=x", 10), CacheAction.STORE_FRESH)

    def test_malformed_stale_while_revalidate_never_serves_stale(self) -> None:
        self.assertEqual(action("max-age=10, stale-while-revalidate=1.5", 11), CacheAction.REVALIDATE)

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(action("max-age=60", 5, "max-age=abc"), CacheAction.REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_drives_decision(self) -> None:
        self.assertEqual(action("max-age=60, s-maxage=600", 300, shared=True), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=60, s-maxage=600", 300), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600, s-maxage=0", 1, shared=True), CacheAction.REVALIDATE)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), expires=1_100, date=1_000), 100)
        self.assertEqual(freshness_lifetime(CacheControl(), expires=900, date=1_000), 0)
        self.assertEqual(freshness_lifetime(CacheControl(max_age=5), expires=1_100, date=1_000), 5)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl()), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=100, response_time=102, now=130, date=95, age_header="10")
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident 28.
        self.assertEqual(age, 40)

    def test_apparent_age_dominates(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=70), 30)

    def test_clock_skew_never_negative(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=200), 0)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            with self.subTest(header=header):
                age = current_age(request_time=0, response_time=0, now=7, age_header=header)
                self.assertEqual(age, 7)

    def test_list_age_header_uses_first_member(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=0, age_header="5, 99"), 5)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action(parse_cache_control("max-age=60"), 30)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(action("max-age=60", 60), CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response in (
            "no-store, max-age=600",
            "max-age=600, immutable, no-store",
            "NO-STORE, stale-while-revalidate=600, public, s-maxage=600",
        ):
            for shared in (True, False):
                with self.subTest(response=response, shared=shared):
                    self.assertEqual(action(response, 0, shared=shared), CacheAction.BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(action("max-age=600, immutable", 0, "no-store"), CacheAction.BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(action("private, max-age=60", 0, shared=True), CacheAction.BYPASS)
        self.assertEqual(action("private, max-age=60", 0), CacheAction.STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        self.assertEqual(action("no-cache, max-age=600, immutable", 0), CacheAction.REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(action("max-age=600", 10, "no-cache"), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", 10, "max-age=5"), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", 10, "max-age=20"), CacheAction.STORE_FRESH)

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        self.assertEqual(action("max-age=600, immutable", 10, "no-cache"), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=600, immutable", 600, "no-cache"), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(response, 59), CacheAction.STORE_FRESH)
        self.assertEqual(action(response, 60), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, 89), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, 90), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(action(response, 70), CacheAction.REVALIDATE)

    def test_proxy_revalidate_and_s_maxage_apply_to_shared_caches(self) -> None:
        swr = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(f"{swr}, proxy-revalidate", 70, shared=True), CacheAction.REVALIDATE)
        self.assertEqual(action(f"{swr}, proxy-revalidate", 70), CacheAction.SERVE_STALE)
        self.assertEqual(action(f"{swr}, s-maxage=60", 70, shared=True), CacheAction.REVALIDATE)
        self.assertEqual(action(f"{swr}, s-maxage=60", 70), CacheAction.SERVE_STALE)

    def test_decision_is_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        decisions = {decide_cache_action(response, 75, shared=True) for _ in range(5)}
        self.assertEqual(len(decisions), 1)


if __name__ == "__main__":
    unittest.main()
