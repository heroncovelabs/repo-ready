import json
import unittest

from repo_ready.typing_coverage_auditor import (
    RETURN_TARGET,
    TypingCoverageReport,
    auditTypingCoverage,
    audit_typing_coverage,
)


def fn(module, name, params=(), returns=None):
    return {"module": module, "name": name, "params": list(params), "returns": returns}


def typed(name, annotation="int"):
    return {"name": name, "annotation": annotation}


class TestHappyPaths(unittest.TestCase):
    def test_fully_typed_module(self) -> None:
        reports = auditTypingCoverage(
            [fn("pkg.core", "add", [typed("a"), typed("b")], "int")]
        )
        self.assertEqual(len(reports), 1)
        report = reports[0]
        self.assertIsInstance(report, TypingCoverageReport)
        self.assertEqual(report.module, "pkg.core")
        self.assertEqual(report.function_count, 1)
        self.assertEqual(report.fully_typed_functions, 1)
        self.assertEqual(report.total_slots, 3)
        self.assertEqual(report.annotated_slots, 3)
        self.assertEqual(report.untyped_params, 0)
        self.assertEqual(report.missing_returns, 0)
        self.assertEqual(report.missing, ())
        self.assertEqual(report.coverage, 1.0)
        self.assertTrue(report.is_fully_typed)

    def test_partially_typed_module(self) -> None:
        reports = auditTypingCoverage(
            [
                fn("pkg.io", "load", [typed("path", "str"), "mode"], None),
                fn("pkg.io", "dump", [typed("data", "bytes")], "None"),
            ]
        )
        report = reports[0]
        self.assertEqual(report.function_count, 2)
        self.assertEqual(report.fully_typed_functions, 1)
        self.assertEqual(report.total_slots, 5)
        self.assertEqual(report.annotated_slots, 3)
        self.assertEqual(report.untyped_params, 1)
        self.assertEqual(report.missing_returns, 1)
        self.assertEqual(report.missing, (("load", "mode"), ("load", RETURN_TARGET)))
        self.assertAlmostEqual(report.coverage, 0.6)
        self.assertFalse(report.is_fully_typed)

    def test_completely_untyped_function(self) -> None:
        report = auditTypingCoverage([fn("m", "f", ["x", "y"])])[0]
        self.assertEqual(report.coverage, 0.0)
        self.assertEqual(report.untyped_params, 2)
        self.assertEqual(report.missing, (("f", "x"), ("f", "y"), ("f", "return")))

    def test_reports_grouped_and_sorted_by_module(self) -> None:
        reports = auditTypingCoverage(
            [
                fn("zeta", "z", [], "int"),
                fn("alpha", "a", ["x"], "int"),
                fn("zeta", "y", [typed("q")]),
            ]
        )
        self.assertEqual([r.module for r in reports], ["alpha", "zeta"])
        self.assertEqual([r.function_count for r in reports], [1, 2])

    def test_missing_sorted_by_function_then_signature_order(self) -> None:
        report = auditTypingCoverage(
            [
                fn("m", "beta", ["z", "a"]),
                fn("m", "alpha", ["k"], "int"),
            ]
        )[0]
        self.assertEqual(
            report.missing,
            (("alpha", "k"), ("beta", "z"), ("beta", "a"), ("beta", "return")),
        )

    def test_input_order_does_not_change_result(self) -> None:
        records = [
            fn("b", "g", ["x"]),
            fn("a", "f", [typed("x")], "int"),
            fn("b", "h", [], "str"),
        ]
        self.assertEqual(auditTypingCoverage(records), auditTypingCoverage(records[::-1]))

    def test_accepts_generator(self) -> None:
        reports = auditTypingCoverage(fn("m", f"f{i}", [], "int") for i in range(3))
        self.assertEqual(reports[0].function_count, 3)

    def test_snake_case_alias(self) -> None:
        self.assertIs(audit_typing_coverage, auditTypingCoverage)

    def test_to_dict_is_json_ready(self) -> None:
        report = auditTypingCoverage([fn("m", "f", ["a", typed("b")], "int")])[0]
        data = report.to_dict()
        self.assertEqual(
            data,
            {
                "module": "m",
                "function_count": 1,
                "fully_typed_functions": 0,
                "total_slots": 3,
                "annotated_slots": 2,
                "untyped_params": 1,
                "missing_returns": 0,
                "coverage": 0.6667,
                "missing": [["f", "a"]],
            },
        )
        json.dumps(data)


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(auditTypingCoverage([]), [])

    def test_params_default_to_empty(self) -> None:
        report = auditTypingCoverage([{"module": "m", "name": "f", "returns": "int"}])[0]
        self.assertEqual(report.total_slots, 1)
        self.assertEqual(report.coverage, 1.0)

    def test_missing_returns_key_means_missing(self) -> None:
        report = auditTypingCoverage([{"module": "m", "name": "f"}])[0]
        self.assertEqual(report.missing_returns, 1)
        self.assertEqual(report.missing, (("f", "return"),))

    def test_blank_annotation_counts_as_missing(self) -> None:
        report = auditTypingCoverage([fn("m", "f", [typed("x", "  ")], "")])[0]
        self.assertEqual(report.untyped_params, 1)
        self.assertEqual(report.missing_returns, 1)

    def test_param_mapping_without_annotation_is_untyped(self) -> None:
        report = auditTypingCoverage([fn("m", "f", [{"name": "x"}], "int")])[0]
        self.assertEqual(report.missing, (("f", "x"),))

    def test_leading_self_and_cls_are_exempt(self) -> None:
        report = auditTypingCoverage(
            [
                fn("m", "A.method", ["self", typed("x")], "int"),
                fn("m", "A.build", ["cls"], "A"),
            ]
        )[0]
        self.assertEqual(report.total_slots, 3)
        self.assertEqual(report.fully_typed_functions, 2)
        self.assertEqual(report.missing, ())

    def test_self_not_in_first_position_is_counted(self) -> None:
        report = auditTypingCoverage([fn("m", "f", [typed("x"), "self"], "int")])[0]
        self.assertEqual(report.missing, (("f", "self"),))

    def test_star_params_are_counted_verbatim(self) -> None:
        report = auditTypingCoverage([fn("m", "f", ["*args", "**kwargs"], "None")])[0]
        self.assertEqual(report.missing, (("f", "*args"), ("f", "**kwargs")))

    def test_duplicate_function_names_are_both_counted(self) -> None:
        report = auditTypingCoverage(
            [fn("m", "f", [typed("x")], "int"), fn("m", "f", ["x"], "str")]
        )[0]
        self.assertEqual(report.function_count, 2)
        self.assertEqual(report.missing, (("f", "x"),))

    def test_coverage_when_no_slots(self) -> None:
        report = TypingCoverageReport("m", 0, 0, 0, 0, 0, 0, ())
        self.assertEqual(report.coverage, 1.0)


class TestErrors(unittest.TestCase):
    def test_functions_must_be_iterable(self) -> None:
        for bad in (None, 42, "functions", b"functions"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                auditTypingCoverage(bad)

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            auditTypingCoverage([("m", "f")])

    def test_names_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            auditTypingCoverage([{"module": 1, "name": "f"}])
        with self.assertRaises(TypeError):
            auditTypingCoverage([{"module": "m"}])
        with self.assertRaises(TypeError):
            auditTypingCoverage([fn("m", "f", [{"annotation": "int"}])])

    def test_blank_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            auditTypingCoverage([fn(" ", "f")])
        with self.assertRaises(ValueError):
            auditTypingCoverage([fn("m", "")])
        with self.assertRaises(ValueError):
            auditTypingCoverage([fn("m", "f", [" "])])

    def test_params_must_be_non_string_iterable(self) -> None:
        for bad in ("xy", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                auditTypingCoverage([{"module": "m", "name": "f", "params": bad}])

    def test_param_must_be_name_or_mapping(self) -> None:
        with self.assertRaises(TypeError):
            auditTypingCoverage([fn("m", "f", [42])])

    def test_annotation_must_be_string_or_none(self) -> None:
        with self.assertRaises(TypeError):
            auditTypingCoverage([fn("m", "f", [typed("x", int)])])
        with self.assertRaises(TypeError):
            auditTypingCoverage([fn("m", "f", [], 0)])

    def test_repeated_parameter_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "repeat"):
            auditTypingCoverage([fn("m", "f", ["x", typed("x")])])


if __name__ == "__main__":
    unittest.main()
