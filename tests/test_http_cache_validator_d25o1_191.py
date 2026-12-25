import unittest

from repo_ready.http_cache_validator_d25o1_191 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_REQUEST_DIRECTIVES = CacheControl()


def action(
    response: str,
    *,
    age: float,
    shared: bool = False,
    request: str = "",
    authorization: bool = False,
) -> CacheAction:
    return decide(
        parse_cache_control(request),
        parse_cache_control(response),
        shared=shared,
        age=age,
        authorization=authorization,
    ).action


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, stale-while-revalidate=30, "
            "must-revalidate, immutable, private, public"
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
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, PUBLIC, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_whitespace_and_quoted_arguments(self) -> None:
        cc = parse_cache_control('  max-age = "300" ,private="Set-Cookie, X-Token", no-cache')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=5"), CacheControl(max_age=5))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)
        cc = parse_cache_control("max-age=abc, max-age=99")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_recorded(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=1e3"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_each_delta_directive_is_validated(self) -> None:
        cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=soon, no-store")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.no_store)

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"', '=,=,"unterminated', "max-age==5", "\x00, ;;", "max-age=١"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(' "7" '), 7)
        for value in (None, "", "-1", "+1", "1.0", "ten", '"'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=-10"), shared=False), 0)
        self.assertEqual(action("max-age=-10", age=0), CacheAction.REVALIDATE)

    def test_malformed_s_maxage_makes_response_stale_for_shared_cache(self) -> None:
        response = parse_cache_control("s-maxage=1.5, max-age=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        self.assertEqual(action("max-age=600", age=1, request="max-age=-1"), CacheAction.REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(response, shared=False, expires=1300, date=1000), 60)

    def test_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=900, date=1000), 0)

    def test_no_explicit_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_and_response_delay(self) -> None:
        age = current_age(date_value=1000, request_time=1000, response_time=1002, now=1010)
        self.assertEqual(age, 10)

    def test_age_header_is_corrected_for_delay(self) -> None:
        age = current_age(date_value=1000, request_time=1000, response_time=1002, now=1002, age_value=30)
        self.assertEqual(age, 32)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(date_value=900, request_time=1000, response_time=1000, now=1005)
        self.assertEqual(age, 105)

    def test_date_in_future_is_clamped(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(NO_REQUEST_DIRECTIVES, parse_cache_control("max-age=60"), shared=False, age=10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(action("max-age=60", age=60), CacheAction.REVALIDATE)
        self.assertEqual(action("", age=0), CacheAction.REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        self.assertEqual(action("max-age=10, s-maxage=300", age=100, shared=True), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=10, s-maxage=300", age=100, shared=False), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=300, s-maxage=10", age=100, shared=True), CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response in (
            "no-store, max-age=600",
            "max-age=600, immutable, no-store",
            "no-store, no-cache",
            "NO-STORE, stale-while-revalidate=600",
        ):
            for shared in (True, False):
                with self.subTest(response=response, shared=shared):
                    self.assertEqual(action(response, age=0, shared=shared), CacheAction.BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(action("max-age=600", age=0, request="no-store"), CacheAction.BYPASS)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(action("no-cache, max-age=600", age=0), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600, immutable", age=0, request="no-cache"), CacheAction.REVALIDATE)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(action("private, max-age=600", age=0, shared=True), CacheAction.BYPASS)
        self.assertEqual(action("private, max-age=600", age=0, shared=False), CacheAction.STORE_FRESH)

    def test_authorized_request_in_shared_cache_needs_explicit_permission(self) -> None:
        self.assertEqual(action("max-age=600", age=0, shared=True, authorization=True), CacheAction.BYPASS)
        self.assertEqual(
            action("public, max-age=600", age=0, shared=True, authorization=True), CacheAction.STORE_FRESH
        )
        self.assertEqual(action("s-maxage=600", age=0, shared=True, authorization=True), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=600", age=0, shared=False, authorization=True), CacheAction.STORE_FRESH)

    def test_request_max_age_caps_acceptable_age(self) -> None:
        self.assertEqual(action("max-age=600", age=100, request="max-age=50"), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", age=40, request="Max-Age=50"), CacheAction.STORE_FRESH)

    def test_immutable_ignores_request_max_age_while_fresh(self) -> None:
        self.assertEqual(action("max-age=600, immutable", age=100, request="max-age=0"), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=60, immutable", age=100), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(response, age=59), CacheAction.STORE_FRESH)
        self.assertEqual(action(response, age=60), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, age=89), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, age=90), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_respects_must_revalidate_and_no_cache(self) -> None:
        self.assertEqual(
            action("max-age=60, stale-while-revalidate=30, must-revalidate", age=70), CacheAction.REVALIDATE
        )
        self.assertEqual(
            action("max-age=60, stale-while-revalidate=30", age=70, request="no-cache"), CacheAction.REVALIDATE
        )

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(action(response, age=70, shared=True), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, age=70, shared=False), CacheAction.REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        request = parse_cache_control("max-age=100")
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(request, response, shared=True, age=75)
        self.assertEqual(first, decide(request, response, shared=True, age=75))
        self.assertEqual(first.action, "serve_stale")


if __name__ == "__main__":
    unittest.main()
