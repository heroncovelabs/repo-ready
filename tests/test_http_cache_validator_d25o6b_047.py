import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o6b_047 as m
from repo_ready.http_cache_validator_d25o6b_047 import (
    ACTIONS,
    CacheDirectives,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in m.__all__:
            self.assertTrue(hasattr(m, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheDirectives())
        self.assertEqual(parse_cache_control(""), CacheDirectives())
        self.assertEqual(parse_cache_control(" , ,"), CacheDirectives())

    def test_case_insensitive_names(self) -> None:
        d = parse_cache_control("MAX-AGE=60, S-Maxage=120, No-Store, PUBLIC, Immutable")
        self.assertEqual(d.max_age, 60)
        self.assertEqual(d.s_maxage, 120)
        self.assertTrue(d.no_store)
        self.assertTrue(d.public)
        self.assertTrue(d.immutable)

    def test_stale_while_revalidate(self) -> None:
        d = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(d.stale_while_revalidate, 30)
        self.assertIsNone(d.s_maxage)

    def test_private_and_no_cache_field_lists(self) -> None:
        d = parse_cache_control('private="Set-Cookie, Age", no-cache="X-Token"')
        self.assertTrue(d.private)
        self.assertEqual(d.private_fields, ("set-cookie", "age"))
        self.assertFalse(d.no_cache)
        self.assertEqual(d.no_cache_fields, ("x-token",))

    def test_bare_no_cache_and_private(self) -> None:
        d = parse_cache_control("no-cache, private")
        self.assertTrue(d.no_cache)
        self.assertTrue(d.private)
        self.assertEqual(d.no_cache_fields, ())

    def test_unknown_directives_ignored(self) -> None:
        d = parse_cache_control("x-custom=abc, max-age=5, weird")
        self.assertEqual(d.max_age, 5)
        self.assertEqual(d.malformed, ())

    def test_negative_age_is_malformed_not_crash(self) -> None:
        d = parse_cache_control("max-age=-1")
        self.assertIsNone(d.max_age)
        self.assertEqual(d.malformed, ("max-age=-1",))

    def test_non_integer_age_is_malformed(self) -> None:
        d = parse_cache_control("max-age=1.5, s-maxage=abc, stale-while-revalidate=")
        self.assertIsNone(d.max_age)
        self.assertIsNone(d.s_maxage)
        self.assertIsNone(d.stale_while_revalidate)
        self.assertEqual(d.malformed, ("max-age=1.5", "s-maxage=abc", "stale-while-revalidate="))

    def test_delta_without_value_is_malformed(self) -> None:
        d = parse_cache_control("max-age")
        self.assertIsNone(d.max_age)
        self.assertEqual(d.malformed, ("max-age",))

    def test_flag_with_value_is_malformed(self) -> None:
        d = parse_cache_control("no-store=yes")
        self.assertFalse(d.no_store)
        self.assertEqual(d.malformed, ("no-store=yes",))

    def test_conflicting_duplicate_age_is_malformed(self) -> None:
        d = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(d.max_age)
        self.assertEqual(d.malformed, ("max-age=20",))

    def test_equal_duplicate_age_is_accepted(self) -> None:
        d = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(d.max_age, 10)
        self.assertEqual(d.malformed, ())

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("max-age=1").max_age = 2  # type: ignore[misc]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)

    def test_malformed_returns_none(self) -> None:
        for value in ["", "-3", "1.0", "ten", "+5", None]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(5)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        d = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(d, shared=True), 300)
        self.assertEqual(freshness_lifetime(d, shared=False), 60)

    def test_s_maxage_alone_for_shared(self) -> None:
        d = parse_cache_control("s-maxage=10")
        self.assertEqual(freshness_lifetime(d, shared=True), 10)
        self.assertEqual(freshness_lifetime(d, shared=False), 0)

    def test_zero_when_no_directive(self) -> None:
        self.assertEqual(freshness_lifetime(CacheDirectives(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_no_headers_age_is_resident_time(self) -> None:
        # request 100, response 100 (no delay), now 130 -> age 30
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)

    def test_date_skew_gives_apparent_age(self) -> None:
        # Date was 90 but response arrived at 100: apparent age 10 at response time.
        self.assertEqual(current_age(request_time=100, response_time=100, now=105, date=90), 15)

    def test_age_header_counts(self) -> None:
        # corrected age = age 20 + delay 2 = 22; resident 5 -> 27
        self.assertEqual(current_age(request_time=100, response_time=102, now=107, date=102, age=20), 27)

    def test_malformed_age_treated_as_absent(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=5, age=parse_age("-1")), 5)

    def test_invalid_order_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=10, response_time=5, now=20)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=5, now=3)

    def test_negative_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=-1, response_time=0, now=0)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=0, now=0, age=-2)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=0, now=float("nan"))

    def test_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            current_age(request_time="0", response_time=0, now=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(request_time=True, response_time=0, now=0)


class TestDecide(unittest.TestCase):
    def resp(self, header: str) -> CacheDirectives:
        return parse_cache_control(header)

    def test_fresh_is_store_fresh(self) -> None:
        d = decide(self.resp("max-age=60"), shared=False, age=10)
        self.assertEqual((d.action, d.reason), ("store_fresh", "fresh"))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(self.resp("max-age=60"), shared=False, age=60).action, "revalidate")

    def test_s_maxage_makes_shared_cache_fresh_longer(self) -> None:
        r = self.resp("max-age=5, s-maxage=100")
        self.assertEqual(decide(r, shared=True, age=50).action, "store_fresh")
        self.assertEqual(decide(r, shared=False, age=50).action, "revalidate")

    def test_no_store_precedence_over_fresh(self) -> None:
        self.assertEqual(decide(self.resp("max-age=60, no-store"), shared=False, age=0).action, "bypass")

    def test_request_no_store_precedence(self) -> None:
        d = decide(self.resp("max-age=60"), shared=True, age=0, request=self.resp("no-store"))
        self.assertEqual((d.action, d.reason), ("bypass", "request no-store"))

    def test_private_bypasses_shared_only(self) -> None:
        r = self.resp("max-age=60, private")
        self.assertEqual(decide(r, shared=True, age=0).action, "bypass")
        self.assertEqual(decide(r, shared=False, age=0).action, "store_fresh")

    def test_public_is_storable_in_shared(self) -> None:
        self.assertEqual(decide(self.resp("max-age=60, public"), shared=True, age=0).action, "store_fresh")

    def test_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        self.assertEqual(decide(self.resp("max-age=60, no-cache"), shared=False, age=0).action, "revalidate")

    def test_request_no_cache_forces_revalidation(self) -> None:
        d = decide(self.resp("max-age=60"), shared=False, age=0, request=self.resp("no-cache"))
        self.assertEqual(d.action, "revalidate")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        r = self.resp("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(r, shared=False, age=15).action, "serve_stale")
        self.assertEqual(decide(r, shared=False, age=40).action, "serve_stale")

    def test_stale_while_revalidate_window_boundary(self) -> None:
        r = self.resp("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(r, shared=False, age=41).action, "revalidate")

    def test_must_revalidate_disables_stale_serving(self) -> None:
        r = self.resp("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(r, shared=False, age=15).action, "revalidate")

    def test_proxy_revalidate_only_for_shared(self) -> None:
        r = self.resp("max-age=10, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(r, shared=True, age=15).action, "revalidate")
        self.assertEqual(decide(r, shared=False, age=15).action, "serve_stale")

    def test_only_if_cached_bypasses_when_stale(self) -> None:
        d = decide(self.resp("max-age=10"), shared=False, age=20, request=self.resp("only-if-cached"))
        self.assertEqual(d.action, "bypass")

    def test_request_max_age_limits_freshness(self) -> None:
        d = decide(self.resp("max-age=100"), shared=False, age=20, request=self.resp("max-age=10"))
        self.assertEqual(d.action, "revalidate")

    def test_negative_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(self.resp("max-age=1"), shared=False, age=-1)

    def test_malformed_header_is_stale_not_crash(self) -> None:
        self.assertEqual(decide(self.resp("max-age=-5"), shared=False, age=0).action, "revalidate")


if __name__ == "__main__":
    unittest.main()
