import copy
import json
import unittest

from repo_ready.bot_bridge_openapi_contract_verifier import (
    VIOLATION_KINDS,
    ContractReport,
    RequiredEndpoint,
    verify_bot_bridge_contract,
)

ERROR_SCHEMA = {
    "type": "object",
    "required": ["code", "message"],
    "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
}


def _error(schema=None):
    ref = {"$ref": "#/components/schemas/Error"}
    return {
        "description": "error",
        "content": {"application/json": {"schema": schema or ref}},
    }


def _doc():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/jobs": {
                "get": {"responses": {"200": {"description": "ok"}, "400": _error()}},
                "post": {"responses": {"default": _error()}},
            },
            "/health": {
                "get": {"responses": {"503": _error(copy.deepcopy(ERROR_SCHEMA))}}
            },
        },
        "components": {"schemas": {"Error": copy.deepcopy(ERROR_SCHEMA)}},
    }


REQUIRED = [("/jobs", "get"), ("/jobs", "post"), ("/health", "get")]
JOBS_GET = [("/jobs", "get")]


def _kinds(report):
    return [v.kind for v in report.violations]


class VerifyContractTests(unittest.TestCase):
    def test_clean_document_passes(self):
        report = verify_bot_bridge_contract(_doc(), REQUIRED)
        self.assertIsInstance(report, ContractReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 3)
        self.assertEqual(report.violations, ())

    def test_json_text_and_bytes_accepted(self):
        text = json.dumps(_doc())
        self.assertTrue(verify_bot_bridge_contract(text, REQUIRED).ok)
        self.assertTrue(verify_bot_bridge_contract(text.encode(), REQUIRED).ok)

    def test_invalid_documents(self):
        for bad in ("{nope", "[]", None, 5, {}, {"paths": []}):
            report = verify_bot_bridge_contract(bad, REQUIRED)
            self.assertFalse(report.ok)
            self.assertEqual(_kinds(report), ["invalid_document"])

    def test_missing_path_and_method(self):
        doc = _doc()
        del doc["paths"]["/health"]
        del doc["paths"]["/jobs"]["post"]
        report = verify_bot_bridge_contract(doc, REQUIRED)
        self.assertEqual(_kinds(report), ["missing_path", "missing_method"])
        self.assertEqual(report.violations[0].path, "/health")
        self.assertEqual(report.violations[1].method, "post")

    def test_method_case_and_endpoint_objects(self):
        report = verify_bot_bridge_contract(
            _doc(), [RequiredEndpoint("/jobs", "get"), ("/jobs", "GET")]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 1)

    def test_missing_error_response(self):
        doc = _doc()
        doc["paths"]["/jobs"]["get"]["responses"] = {"200": {"description": "ok"}}
        report = verify_bot_bridge_contract(doc, JOBS_GET)
        self.assertEqual(_kinds(report), ["missing_error_response"])

    def test_no_responses_object(self):
        doc = _doc()
        del doc["paths"]["/jobs"]["get"]["responses"]
        report = verify_bot_bridge_contract(doc, JOBS_GET)
        self.assertEqual(_kinds(report), ["missing_error_response"])

    def test_envelope_missing_property_and_wrong_type(self):
        doc = _doc()
        schema = doc["components"]["schemas"]["Error"]
        del schema["properties"]["message"]
        schema["properties"]["code"]["type"] = "integer"
        report = verify_bot_bridge_contract(doc, JOBS_GET)
        self.assertEqual(_kinds(report), ["invalid_error_envelope"])
        self.assertIn("missing property 'message'", report.violations[0].message)
        self.assertIn("should be string, found integer", report.violations[0].message)

    def test_envelope_property_not_required(self):
        doc = _doc()
        doc["components"]["schemas"]["Error"]["required"] = ["code"]
        report = verify_bot_bridge_contract(doc, JOBS_GET)
        self.assertIn("'message' is not required", report.violations[0].message)

    def test_envelope_not_json_or_not_object(self):
        doc = _doc()
        doc["paths"]["/jobs"]["get"]["responses"]["400"] = {"description": "x"}
        doc["paths"]["/jobs"]["post"]["responses"]["default"] = _error({"type": "string"})
        report = verify_bot_bridge_contract(doc, REQUIRED[:2])
        self.assertEqual(_kinds(report), ["invalid_error_envelope"] * 2)
        self.assertIn("no content", report.violations[0].message)
        self.assertIn("not object", report.violations[1].message)

    def test_custom_envelope(self):
        report = verify_bot_bridge_contract(
            _doc(), JOBS_GET, {"code": "string", "retryable": "boolean"}
        )
        self.assertEqual(_kinds(report), ["invalid_error_envelope"])
        self.assertIn("'retryable'", report.violations[0].message)

    def test_ref_problems_are_reported_not_raised(self):
        doc = _doc()
        expectations = {
            "#/components/schemas/Error": "cycle",
            "#/components/schemas/Gone": "unresolvable",
            "http://example.invalid/y": "unsupported",
        }
        for ref, word in expectations.items():
            doc["components"]["schemas"]["Error"] = {"$ref": ref}
            report = verify_bot_bridge_contract(doc, JOBS_GET)
            self.assertIn(word, report.violations[0].message)

    def test_violations_sorted_and_deterministic(self):
        doc = {"paths": {}}
        required = [("/z", "get"), ("/a", "post"), ("/a", "get")]
        first = verify_bot_bridge_contract(doc, required)
        second = verify_bot_bridge_contract(doc, list(reversed(required)))
        self.assertEqual(first, second)
        self.assertEqual(
            [v.path for v in first.violations], ["/a", "/a", "/z"]
        )

    def test_to_dict_is_json_serializable(self):
        report = verify_bot_bridge_contract({"paths": {}}, [("/a", "get")])
        data = json.loads(json.dumps(report.to_dict()))
        self.assertFalse(data["ok"])
        self.assertIn(data["violations"][0]["kind"], VIOLATION_KINDS)

    def test_invalid_arguments_raise(self):
        doc = _doc()
        for bad in ("/jobs", [("jobs", "get")], [("/jobs", "fetch")], [("/jobs",)], [5]):
            with self.assertRaises((TypeError, ValueError)):
                verify_bot_bridge_contract(doc, bad)
        with self.assertRaises(ValueError):
            verify_bot_bridge_contract(doc, REQUIRED, {"code": "text"})
        with self.assertRaises(TypeError):
            verify_bot_bridge_contract(doc, REQUIRED, ["code"])

    def test_input_not_mutated(self):
        doc = _doc()
        before = copy.deepcopy(doc)
        verify_bot_bridge_contract(doc, REQUIRED)
        self.assertEqual(doc, before)


if __name__ == "__main__":
    unittest.main()
