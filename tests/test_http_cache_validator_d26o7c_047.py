import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d26o7c_047 as mod
from repo_ready.http_cache_validator_d26o7c_047 import (
    ACTIONS,
    CacheControl,
    CacheDecision,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

NONE = CacheControl()


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("bypass", "revalidate", "serve_stale", "store_fresh"))


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), NONE)
        self.assertEqual(parse_cache_control(""), NONE)
        self.assertEqual(parse_cache_control(" , ,"), NONE)

    def test_case_insensitive_names(self) -> None:
        control = parse_cache_control("Max-Age=60, S-MAXAGE=120, NO-CACHE, Private")
        self.assertEqual(control.max_age, 60)
        self.assertEqual(control.s_maxage, 120)
        self.assertTrue(control.no_cache)
        self.assertTrue(control.private)
        self.assertFalse(control.public)

    def test_all_directives(self) -> None:
        control = parse_cache_control(
            "public, no-store, must-revalidate, proxy-revalidate, immutable, "
            "stale-while-revalidate=30, stale-if-error=300"
        )
        self.assertTrue(control.public)
        self.assertTrue(control.no_store)
        self.assertTrue(control.must_revalidate)
        self.assertTrue(control.proxy_revalidate)
        self.assertTrue(control.immutable)
        self.assertEqual(control.stale_while_revalidate, 30)
        self.assertEqual(control.stale_if_error, 300)
        self.assertEqual(control.invalid, ())

    def test_quoted_field_names_do_not_split(self) -> None:
        control = parse_cache_control('no-cache="Set-Cookie, Age", max-age=5')
        self.assertTrue(control.no_cache)
        self.assertEqual(control.max_age, 5)
        self.assertEqual(control.invalid, ())

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_malformed_delta_values_are_ignored_and_recorded(self) -> None:
        control = parse_cache_control("max-age=-1, s-maxage=abc, stale-while-revalidate=1.5, stale-if-error=")
        self.assertIsNone(control.max_age)
        self.assertIsNone(control.s_maxage)
        self.assertIsNone(control.stale_while_revalidate)
        self.assertIsNone(control.stale_if_error)
        self.assertEqual(control.invalid, ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"))

    def test_delta_without_value_is_invalid(self) -> None:
        control = parse_cache_control("max-age")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.invalid, ("max-age",))

    def test_conflicting_duplicates_are_invalid(self) -> None:
        control = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.invalid, ("max-age",))

    def test_repeated_identical_duplicates_are_accepted(self) -> None:
        control = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(control.max_age, 10)
        self.assertEqual(control.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), NONE)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("max-age=1").max_age = 2  # type: ignore[misc]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)

    def test_malformed_or_negative_is_none(self) -> None:
        for value in ["", "-1", "1.0", "abc", "1 2", "+3"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_absent(self) -> None:
        self.assertIsNone(parse_age(None))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(5)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_prefers_s_maxage(self) -> None:
        control = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(control, shared=True), 600)

    def test_private_ignores_s_maxage(self) -> None:
        control = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(control, shared=False), 60)

    def test_s_maxage_alone_for_private_cache_is_none(self) -> None:
        self.assertIsNone(freshness_lifetime(parse_cache_control("s-maxage=10"), shared=False))

    def test_none_when_absent(self) -> None:
        self.assertIsNone(freshness_lifetime(NONE, shared=True))

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime({}, shared=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            freshness_lifetime(NONE, shared=1)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_no_age_header_no_date(self) -> None:
        # request at 100, response at 100.5, now at 110: resident 9.5, delay 0.5
        age = current_age(age_header=None, date=None, request_time=100, response_time=100.5, now=110)
        self.assertAlmostEqual(age, 10.0)

    def test_age_header_dominates_apparent_age(self) -> None:
        # date 1000 is 5 s before response 1005; age header 30 wins; now 1010 -> resident 5
        age = current_age(age_header=30, date=1000, request_time=1005, response_time=1005, now=1010)
        self.assertAlmostEqual(age, 35.0)

    def test_apparent_age_dominates_age_header(self) -> None:
        # apparent age 50, age header 10: corrected initial age 50, resident 0
        age = current_age(age_header=10, date=1000, request_time=1050, response_time=1050, now=1050)
        self.assertAlmostEqual(age, 50.0)

    def test_fresh_response_age_zero(self) -> None:
        age = current_age(age_header=None, date=None, request_time=5, response_time=5, now=5)
        self.assertEqual(age, 0.0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            current_age(age_header=-1, date=None, request_time=0, response_time=0, now=0)
        with self.assertRaises(ValueError):
            current_age(age_header=True, date=None, request_time=0, response_time=0, now=0)
        with self.assertRaises(ValueError):
            current_age(age_header=None, date=None, request_time=5, response_time=4, now=6)
        with self.assertRaises(ValueError):
            current_age(age_header=None, date=None, request_time=0, response_time=float("nan"), now=0)
        with self.assertRaises(TypeError):
            current_age(age_header=None, date=None, request_time="0", response_time=0, now=0)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_fresh_is_store_fresh(self) -> None:
        d = decide(parse_cache_control("max-age=60"), NONE, age=10, shared=False)
        self.assertEqual(d, CacheDecision("store_fresh", "fresh"))

    def test_stale_without_window_revalidates(self) -> None:
        d = decide(parse_cache_control("max-age=60"), NONE, age=60, shared=False)
        self.assertEqual(d.action, "revalidate")

    def test_no_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(NONE, NONE, age=0, shared=True).action, "revalidate")

    def test_s_maxage_override_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(response, NONE, age=50, shared=True).action, "store_fresh")
        self.assertEqual(decide(response, NONE, age=50, shared=False).action, "revalidate")

    def test_request_max_age_caps_lifetime(self) -> None:
        response = parse_cache_control("max-age=100")
        request = parse_cache_control("max-age=5")
        self.assertEqual(decide(response, request, age=10, shared=False).action, "revalidate")
        self.assertEqual(decide(response, request, age=4, shared=False).action, "store_fresh")

    def test_no_store_precedence(self) -> None:
        response = parse_cache_control("max-age=100, no-store")
        self.assertEqual(decide(response, NONE, age=0, shared=False).action, "bypass")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(parse_cache_control("max-age=100"), request, age=0, shared=True).action, "bypass")

    def test_no_store_beats_no_cache(self) -> None:
        response = parse_cache_control("no-cache, no-store")
        self.assertEqual(decide(response, NONE, age=0, shared=True).reason, "no-store")

    def test_private_bypasses_shared_only(self) -> None:
        response = parse_cache_control("private, max-age=100")
        self.assertEqual(decide(response, NONE, age=0, shared=True).action, "bypass")
        self.assertEqual(decide(response, NONE, age=0, shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=100"), NONE, age=0, shared=False).action, "revalidate")
        self.assertEqual(decide(parse_cache_control("max-age=100"), parse_cache_control("no-cache"), age=0, shared=False).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, NONE, age=70, shared=False).action, "serve_stale")
        self.assertEqual(decide(response, NONE, age=89, shared=False).action, "serve_stale")
        self.assertEqual(decide(response, NONE, age=90, shared=False).action, "revalidate")

    def test_stale_while_revalidate_disabled_by_must_revalidate(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, NONE, age=70, shared=False).action, "revalidate")

    def test_proxy_revalidate_only_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, NONE, age=70, shared=True).action, "revalidate")
        self.assertEqual(decide(response, NONE, age=70, shared=False).action, "serve_stale")

    def test_malformed_lifetime_is_not_used(self) -> None:
        response = parse_cache_control("max-age=-5")
        self.assertEqual(decide(response, NONE, age=0, shared=False).action, "revalidate")

    def test_input_validation(self) -> None:
        with self.assertRaises(TypeError):
            decide({}, NONE, age=0, shared=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(NONE, NONE, age="1", shared=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(NONE, NONE, age=-1, shared=True)
        with self.assertRaises(ValueError):
            decide(NONE, NONE, age=float("inf"), shared=True)
        with self.assertRaises(TypeError):
            decide(NONE, NONE, age=0, shared="yes")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
