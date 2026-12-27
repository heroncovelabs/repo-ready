import copy
import json
import unittest

from repo_ready.openapi_diff_d27o9b_102 import (
    BREAKING_KINDS,
    NON_BREAKING_KINDS,
    HTTP_METHODS,
    ApiChange,
    OpenApiDiffReport,
    compareOpenApi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _json_response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def _only(report):
    """Return the single change of ``report``, failing if there is not exactly one."""
    if len(report.changes) != 1:
        raise AssertionError(f"expected one change, got {report.changes}")
    return report.changes[0]


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _json_response({"type": "object"})},
            },
            "post": {
                "requestBody": _json_body({"type": "object"}),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


class TestIdenticalDocuments(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = compareOpenApi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_json_text_inputs_are_accepted(self):
        report = compareOpenApi(json.dumps(BASE), json.dumps(BASE))
        self.assertFalse(report.has_breaking_changes)

    def test_missing_paths_is_an_empty_document(self):
        report = compareOpenApi({"openapi": "3.0.3"}, {"openapi": "3.0.3"})
        self.assertEqual(report.changes, ())


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.path), ("path_removed", True, "/users/{id}"))

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.method), ("endpoint_removed", True, "delete"))

    def test_added_path_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = compareOpenApi(BASE, candidate)
        self.assertEqual(_kinds(report), [("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.method), ("endpoint_added", False, "patch"))

    def test_added_response_status_code_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["404"] = {"description": "missing"}
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.target), ("response_added", False, "responses.404"))

    def test_removed_response_status_code_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["201"]
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.target), ("response_removed", True, "responses.201"))


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "token", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.target), ("required_parameter_added", True, "header:token"))

    def test_optional_parameter_that_became_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("required_parameter_added", True))

    def test_parameter_that_became_optional_is_non_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = False
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_made_optional", False))

    def test_new_optional_parameter_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_added", False))

    def test_removed_parameter_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"] = []
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_removed", False))

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [1, 2]
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.target), ("enum_narrowed", True, "query:limit"))

    def test_path_level_parameter_inherited_by_operations(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"][0]["schema"]["type"] = "integer"
        report = compareOpenApi(BASE, candidate)
        # The path-level parameter applies to both GET and DELETE; each reports it once.
        self.assertEqual(
            [(c.kind, c.method) for c in report.changes],
            [("type_changed", "get"), ("type_changed", "delete")],
        )


class TestRequestBodies(unittest.TestCase):
    def test_request_body_that_became_required_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.target), ("request_body_required", True, "requestBody"))

    def test_added_required_request_body_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = _json_body({"type": "object"}, required=True)
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_required", True))

    def test_request_body_that_became_optional_is_non_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"]["required"] = True
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = False
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_made_optional", False))

    def test_added_optional_request_body_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = _json_body({"type": "object"})
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_added", False))

    def test_removed_request_body_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["requestBody"]
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_removed", False))

    def test_removed_request_media_type_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        report = compareOpenApi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.breaking, c.target) for c in report.changes],
            [
                ("media_type_removed", True, "requestBody[application/json]"),
                ("media_type_added", False, "requestBody[application/xml]"),
            ],
        )

    def test_removed_response_media_type_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["responses"]["200"]["content"] = {}
        change = _only(compareOpenApi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("media_type_removed", True))


class TestRequestSchemas(unittest.TestCase):
    def _body_base(self, schema):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"] = _json_body(schema)
        return base

    def test_newly_required_request_field_is_breaking(self):
        base = self._body_base({"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = self._body_base(
            {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        )
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual(
            (change.kind, change.breaking, change.target),
            ("request_field_required", True, "requestBody[application/json].name"),
        )

    def test_new_required_request_field_is_breaking(self):
        base = self._body_base({"type": "object", "properties": {}})
        candidate = self._body_base({"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_required", True))

    def test_request_field_that_became_optional_is_non_breaking(self):
        base = self._body_base({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        candidate = self._body_base({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_made_optional", False))

    def test_additive_optional_field_is_non_breaking(self):
        base = self._body_base({"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = self._body_base(
            {"type": "object", "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}}}
        )
        report = compareOpenApi(base, candidate)
        self.assertEqual(_kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        base = self._body_base({"type": "object", "properties": {"name": {"type": "string"}, "x": {"type": "string"}}})
        candidate = self._body_base({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_removed", False))

    def test_request_enum_gained_value_is_non_breaking(self):
        base = self._body_base({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        candidate = self._body_base(
            {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}}
        )
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = self._body_base({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        candidate = self._body_base({"type": "object", "properties": {"color": {"type": "string"}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_removed", False))

    def test_request_enum_value_removed_is_breaking(self):
        base = self._body_base({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        candidate = self._body_base({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_request_enum_added_to_field_that_had_none_is_breaking(self):
        base = self._body_base({"type": "object", "properties": {"color": {"type": "string"}}})
        candidate = self._body_base({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_changed_field_type_is_breaking(self):
        base = self._body_base({"type": "object", "properties": {"age": {"type": "integer"}}})
        candidate = self._body_base({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("type_changed", True))


class TestResponses(unittest.TestCase):
    def _resp_base(self, schema):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["responses"]["200"] = _json_response(schema)
        return base

    def test_removed_response_property_is_breaking(self):
        base = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        candidate = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual(
            (change.kind, change.breaking, change.target),
            ("response_property_removed", True, "responses.200[application/json].name"),
        )

    def test_added_response_property_is_non_breaking(self):
        base = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_added", False))

    def test_response_property_made_optional_is_breaking(self):
        base = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        candidate = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_made_optional", True))

    def test_response_property_made_required_is_non_breaking(self):
        base = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = self._resp_base({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_made_required", False))

    def test_response_enum_narrowed_is_breaking(self):
        base = self._resp_base({"type": "string", "enum": ["a", "b"]})
        candidate = self._resp_base({"type": "string", "enum": ["a"]})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_response_enum_added_to_field_that_had_none_is_breaking(self):
        base = self._resp_base({"type": "string"})
        candidate = self._resp_base({"type": "string", "enum": ["a"]})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_response_enum_widened_is_non_breaking(self):
        base = self._resp_base({"type": "string", "enum": ["a"]})
        candidate = self._resp_base({"type": "string", "enum": ["a", "b"]})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_and_array_changes_report_full_path(self):
        def schema(address_required, zip_type):
            address = {
                "type": "object",
                "properties": {"zip": {"type": zip_type}, "street": {"type": "string"}},
            }
            if address_required:
                address["required"] = ["zip"]
            return {
                "type": "object",
                "properties": {
                    "user": {
                        "type": "object",
                        "properties": {
                            "address": address,
                            "tags": {"type": "array", "items": {"type": "string", "enum": ["x"]}},
                        },
                    }
                },
            }

        base = _spec({"/u": {"post": {"requestBody": _json_body(schema(False, "string")), "responses": {}}}})
        candidate = _spec({"/u": {"post": {"requestBody": _json_body(schema(True, "integer")), "responses": {}}}})
        report = compareOpenApi(base, candidate)
        self.assertEqual(
            [(c.kind, c.target) for c in report.changes],
            [
                ("request_field_required", "requestBody[application/json].user.address.zip"),
                ("type_changed", "requestBody[application/json].user.address.zip"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_array_item_enum_change_is_reported(self):
        def schema(items):
            return {"type": "object", "properties": {"tags": {"type": "array", "items": items}}}

        base = _spec({"/u": {"get": {"responses": {"200": _json_response(schema({"type": "string", "enum": ["x", "y"]}))}}}})
        candidate = _spec({"/u": {"get": {"responses": {"200": _json_response(schema({"type": "string", "enum": ["x"]}))}}}})
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual(
            (change.kind, change.breaking, change.target),
            ("enum_narrowed", True, "responses.200[application/json].tags[]"),
        )

    def test_local_ref_is_resolved(self):
        base = _spec(
            {"/u": {"get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/U"}) }}}},
            components={"schemas": {"U": {"type": "object", "properties": {"id": {"type": "string"}}}}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["U"]["properties"] = {}
        change = _only(compareOpenApi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_removed", True))

    def test_recursive_schema_terminates(self):
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/N"}}},
        }
        base = _spec(
            {"/n": {"get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/N"})}}}},
            components={"schemas": {"N": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["N"]["properties"]["name"] = {"type": "string"}
        report = compareOpenApi(base, candidate)
        self.assertEqual(_kinds(report), [("response_property_added", False)])

    def test_unresolvable_ref_raises(self):
        base = _spec({"/u": {"get": {"responses": {"200": _json_response({"$ref": "#/components/schemas/Missing"})}}}})
        with self.assertRaises(ValueError):
            compareOpenApi(base, base)


class TestReportContract(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/zeta"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["500"] = {"description": "err"}
        forward = compareOpenApi(BASE, candidate)
        backward = compareOpenApi(json.loads(json.dumps(BASE)), json.loads(json.dumps(candidate)))
        self.assertEqual(forward.changes, backward.changes)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in forward.changes],
            sorted(
                [(c.path, c.method, c.kind) for c in forward.changes],
                key=lambda t: (t[0], -1 if t[1] is None else HTTP_METHODS.index(t[1]), t[2]),
            ),
        )

    def test_breaking_flag_matches_kind_tables(self):
        self.assertFalse(BREAKING_KINDS & NON_BREAKING_KINDS)
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/orders"] = {}
        report = compareOpenApi(BASE, candidate)
        for change in report.changes:
            self.assertIsInstance(change, ApiChange)
            self.assertIs(change.breaking, change.kind in BREAKING_KINDS)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.breaking_changes), 1)

    def test_gate_is_false_when_only_non_breaking_changes(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = compareOpenApi(BASE, candidate)
        self.assertIs(report.has_breaking_changes, False)

    def test_to_dict_contains_verdict_and_changes(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]
        data = compareOpenApi(BASE, candidate).to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertEqual(data["changes"][0]["path"], "/users")

    def test_malformed_input_is_rejected(self):
        with self.assertRaises(ValueError):
            compareOpenApi("{not json", BASE)
        with self.assertRaises(TypeError):
            compareOpenApi([], BASE)
        with self.assertRaises(ValueError):
            compareOpenApi({"paths": []}, BASE)


if __name__ == "__main__":
    unittest.main()
