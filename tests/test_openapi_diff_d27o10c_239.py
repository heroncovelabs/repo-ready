import copy
import unittest

from repo_ready.openapi_diff_d27o10c_239 import (
    CHANGE_KINDS,
    ChangeRecord,
    OpenApiDiffResult,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _response({"type": "array", "items": {"type": "object"}})},
            },
            "post": {
                "requestBody": _body({"type": "object", "properties": {"name": {"type": "string"}}}),
                "responses": {"201": _response({"type": "object"})},
            },
        },
        "/health": {"get": {"responses": {"200": _response({"type": "object"})}}},
    }
)


def _with(mutate):
    candidate = copy.deepcopy(BASE)
    mutate(candidate)
    return candidate


def _kinds(result: OpenApiDiffResult) -> list[tuple[str, bool]]:
    return [(change.kind, change.breaking) for change in result.changes]


def _single(base, candidate, kind, breaking):
    """Assert the comparison yields exactly one record, of ``kind``, with ``breaking``."""
    result = compare_openapi(base, candidate)
    assert _kinds(result) == [(kind, breaking)], result.changes
    assert result.has_breaking_changes is breaking
    return result.changes[0]


class TestIdentity(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_kinds_are_documented_and_unique(self):
        self.assertEqual(len(CHANGE_KINDS), len(set(CHANGE_KINDS)))


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _with(lambda d: d["paths"].pop("/health"))
        change = _single(BASE, candidate, "path_removed", True)
        self.assertEqual(change.path, "/health")

    def test_removed_method_is_breaking(self):
        candidate = _with(lambda d: d["paths"]["/users"].pop("post"))
        change = _single(BASE, candidate, "operation_removed", True)
        self.assertEqual((change.path, change.method), ("/users", "post"))

    def test_removed_response_status_is_breaking(self):
        candidate = _with(lambda d: d["paths"]["/users"]["post"]["responses"].pop("201"))
        change = _single(BASE, candidate, "response_removed", True)
        self.assertEqual(change.status, "201")

    def test_removed_response_property_is_breaking(self):
        base = _spec({"/u": {"get": {"responses": {"200": _response(
            {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})}}}})
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["name"]
        change = _single(base, candidate, "property_removed", True)
        self.assertEqual(change.field, "/properties/name")

    def test_removed_response_media_type_is_breaking(self):
        candidate = _with(lambda d: d["paths"]["/health"]["get"]["responses"]["200"]["content"].pop("application/json"))
        change = _single(BASE, candidate, "media_type_removed", True)
        self.assertEqual(change.media_type, "application/json")

    def test_removed_request_media_type_is_breaking(self):
        candidate = _with(lambda d: d["paths"]["/users"]["post"]["requestBody"]["content"].pop("application/json"))
        change = _single(BASE, candidate, "media_type_removed", True)
        self.assertEqual(change.media_type, "application/json")


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_query_param_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        change = _single(BASE, _with(mutate), "parameter_added", True)
        self.assertEqual((change.parameter, change.location), ("q", "query"))

    def test_new_optional_param_is_not_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        change = _single(BASE, _with(mutate), "parameter_added", False)
        self.assertEqual(change.parameter, "q")

    def test_optional_param_that_became_required_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _single(BASE, _with(mutate), "parameter_became_required", True)
        self.assertEqual(change.parameter, "limit")

    def test_newly_required_request_field_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name"]
        change = _single(BASE, _with(mutate), "field_became_required", True)
        self.assertEqual(change.field, "/properties/name")

    def test_new_required_request_field_is_breaking(self):
        def mutate(d):
            schema = d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
            schema["properties"]["age"] = {"type": "integer"}
            schema["required"] = ["age"]
        change = _single(BASE, _with(mutate), "property_added", True)
        self.assertEqual(change.field, "/properties/age")

    def test_request_body_became_required_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["post"]["requestBody"]["required"] = True
        _single(BASE, _with(mutate), "request_body_became_required", True)

    def test_added_required_request_body_is_breaking(self):
        candidate = _with(lambda d: d["paths"]["/health"]["get"].update({"requestBody": _body({"type": "object"}, required=True)}))
        _single(BASE, candidate, "request_body_added", True)


class TestAdditiveAndRelaxing(unittest.TestCase):
    def test_added_path_is_not_breaking(self):
        candidate = _with(lambda d: d["paths"].update({"/new": {"get": {}}}))
        change = _single(BASE, candidate, "path_added", False)
        self.assertEqual(change.path, "/new")

    def test_added_method_is_not_breaking(self):
        candidate = _with(lambda d: d["paths"]["/health"].update({"delete": {}}))
        change = _single(BASE, candidate, "operation_added", False)
        self.assertEqual((change.path, change.method), ("/health", "delete"))

    def test_added_status_code_is_not_breaking(self):
        candidate = _with(lambda d: d["paths"]["/users"]["post"]["responses"].update({"409": _response({"type": "object"})}))
        change = _single(BASE, candidate, "response_added", False)
        self.assertEqual(change.status, "409")

    def test_added_response_property_is_not_breaking(self):
        candidate = _with(lambda d: d["paths"]["/health"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
                          .update({"properties": {"ok": {"type": "boolean"}}}))
        change = _single(BASE, candidate, "property_added", False)
        self.assertEqual(change.field, "/properties/ok")

    def test_added_optional_request_field_is_not_breaking(self):
        def mutate(d):
            schema = d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
            schema["properties"]["nickname"] = {"type": "string"}
        _single(BASE, _with(mutate), "property_added", False)

    def test_request_field_that_became_optional_is_not_breaking(self):
        base = _with(lambda d: d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
                     .update({"required": ["name"]}))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = []
        _single(base, candidate, "field_became_optional", False)

    def test_parameter_that_became_optional_is_not_breaking(self):
        base = _with(lambda d: d["paths"]["/users"]["get"]["parameters"][0].update({"required": True}))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = False
        _single(base, candidate, "parameter_became_optional", False)

    def test_request_body_that_became_optional_is_not_breaking(self):
        base = _with(lambda d: d["paths"]["/users"]["post"].update({"requestBody": _body({"type": "object"}, required=True)}))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = False
        _single(base, candidate, "request_body_became_optional", False)

    def test_removed_optional_request_field_is_not_breaking(self):
        def mutate(d):
            del d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]
        _single(BASE, _with(mutate), "property_removed", False)

    def test_removed_optional_param_is_not_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["get"]["parameters"] = []
        _single(BASE, _with(mutate), "parameter_removed", False)

    def test_response_property_that_became_required_is_not_breaking(self):
        base = _spec({"/u": {"get": {"responses": {"200": _response(
            {"type": "object", "properties": {"id": {"type": "string"}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["required"] = ["id"]
        _single(base, candidate, "field_became_required", False)

    def test_response_property_that_became_optional_is_breaking(self):
        base = _spec({"/u": {"get": {"responses": {"200": _response(
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})}}}})
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["required"]
        _single(base, candidate, "field_became_optional", True)

    def test_added_optional_param_is_not_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query", "schema": {"type": "integer"}})
        _single(BASE, _with(mutate), "parameter_added", False)


class TestTypeChanges(unittest.TestCase):
    def test_request_field_type_change_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"] = {"type": "integer"}
        change = _single(BASE, _with(mutate), "schema_type_changed", True)
        self.assertEqual(change.field, "/properties/name")

    def test_parameter_type_change_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["get"]["parameters"][0]["schema"]["type"] = "string"
        change = _single(BASE, _with(mutate), "schema_type_changed", True)
        self.assertEqual(change.parameter, "limit")

    def test_response_property_type_change_is_breaking(self):
        base = _spec({"/u": {"get": {"responses": {"200": _response(
            {"type": "object", "properties": {"id": {"type": "string"}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"] = {"type": "integer"}
        _single(base, candidate, "schema_type_changed", True)


class TestEnums(unittest.TestCase):
    def test_request_enum_gained_value_is_not_breaking(self):
        base = _with(lambda d: d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
                     .update({"role": {"type": "string", "enum": ["admin", "user"]}}))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"].append("guest")
        _single(base, candidate, "enum_widened", False)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _with(lambda d: d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
                     .update({"role": {"type": "string", "enum": ["admin", "user"]}}))
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"]
        _single(base, candidate, "enum_widened", False)

    def test_enum_added_to_parameter_without_one_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [1, 2]
        change = _single(BASE, _with(mutate), "enum_narrowed", True)
        self.assertEqual(change.parameter, "limit")

    def test_enum_added_to_request_field_without_one_is_breaking(self):
        def mutate(d):
            d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["a"]
        _single(BASE, _with(mutate), "enum_narrowed", True)

    def test_request_enum_narrowed_is_breaking(self):
        base = _with(lambda d: d["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
                     .update({"role": {"type": "string", "enum": ["admin", "user"]}}))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"].remove("user")
        change = _single(base, candidate, "enum_narrowed", True)
        self.assertEqual(change.field, "/properties/role")

    def test_response_enum_narrowed_is_breaking(self):
        base = _spec({"/u": {"get": {"responses": {"200": _response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["state"]["enum"] = ["on"]
        _single(base, candidate, "enum_narrowed", True)

    def test_response_enum_gained_value_is_not_breaking(self):
        base = _spec({"/u": {"get": {"responses": {"200": _response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/u"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["state"]["enum"].append("off")
        _single(base, candidate, "enum_widened", False)


class TestNestedSchemas(unittest.TestCase):
    def _nested(self, inner):
        return _spec({"/o": {"get": {"responses": {"200": _response({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": inner}},
        })}}}})

    def test_nested_object_field_removed_is_breaking(self):
        base = self._nested({"zip": {"type": "string"}, "city": {"type": "string"}})
        candidate = self._nested({"zip": {"type": "string"}})
        change = _single(base, candidate, "property_removed", True)
        self.assertEqual(change.field, "/properties/address/properties/city")

    def test_nested_object_field_added_optional_is_not_breaking(self):
        base = self._nested({"zip": {"type": "string"}})
        candidate = self._nested({"zip": {"type": "string"}, "city": {"type": "string"}})
        change = _single(base, candidate, "property_added", False)
        self.assertEqual(change.field, "/properties/address/properties/city")

    def test_nested_field_type_change_is_breaking(self):
        base = self._nested({"zip": {"type": "string"}})
        candidate = self._nested({"zip": {"type": "integer"}})
        change = _single(base, candidate, "schema_type_changed", True)
        self.assertEqual(change.field, "/properties/address/properties/zip")

    def test_array_item_field_changes_are_reported(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({
            "type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "x": {"type": "string"}}},
        })}}}})
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]["properties"]["x"]
        change = _single(base, candidate, "property_removed", True)
        self.assertEqual(change.field, "/items/properties/x")

    def test_nested_request_field_newly_required_is_breaking(self):
        base = _spec({"/p": {"post": {"requestBody": _body({
            "type": "object", "properties": {"geo": {"type": "object", "properties": {"lat": {"type": "number"}}}},
        }), "responses": {"200": _response({"type": "object"})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/p"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["geo"]["required"] = ["lat"]
        change = _single(base, candidate, "field_became_required", True)
        self.assertEqual(change.field, "/properties/geo/properties/lat")

    def test_nested_enum_narrowed_inside_array_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({
            "type": "array", "items": {"type": "string", "enum": ["x", "y"]},
        })}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]["enum"] = ["x"]
        change = _single(base, candidate, "enum_narrowed", True)
        self.assertEqual(change.field, "/items")

    def test_ref_resolved_schema_is_compared(self):
        base = _spec({"/u": {"get": {"responses": {"200": {"$ref": "#/components/responses/User"}}}}},
                     components={"responses": {"User": _response({"$ref": "#/components/schemas/User"})},
                                 "schemas": {"User": {"type": "object", "properties": {"id": {"type": "string"}, "n": {"type": "string"}}}}})
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["n"]
        change = _single(base, candidate, "property_removed", True)
        self.assertEqual(change.path, "/u")

    def test_recursive_schema_terminates(self):
        tree = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec({"/t": {"get": {"responses": {"200": _response({"$ref": "#/components/schemas/Node"})}}}},
                     components={"schemas": {"Node": tree}})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = compare_openapi(base, candidate)
        self.assertEqual(_kinds(result), [("property_added", False)])


class TestParameterAndBodyFlows(unittest.TestCase):
    def test_path_level_parameter_is_shared_by_operations(self):
        base = _spec({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}],
                                  "get": {"responses": {"200": _response({"type": "object"})}}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/u/{id}"]["parameters"][0]["schema"] = {"type": "integer"}
        change = _single(base, candidate, "schema_type_changed", True)
        self.assertEqual((change.path, change.method, change.parameter), ("/u/{id}", "get", "id"))

    def test_parameter_ref_is_resolved(self):
        base = _spec({"/u": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}],
                                     "responses": {"200": _response({"type": "object"})}}}},
                     components={"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}})
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        _single(base, candidate, "parameter_became_required", True)


class TestGateAndOrdering(unittest.TestCase):
    def test_records_are_sorted_and_deterministic(self):
        candidate = _with(lambda d: (d["paths"].pop("/health"),
                                     d["paths"]["/users"].pop("post"),
                                     d["paths"].update({"/aaa": {"get": {}}})))
        first = compare_openapi(BASE, candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/aaa", "/health", "/users"])
        self.assertIsInstance(first.changes, tuple)
        self.assertIsInstance(first.changes[0], ChangeRecord)

    def test_gate_is_true_only_when_a_breaking_change_exists(self):
        added = _with(lambda d: d["paths"].update({"/new": {"get": {}}}))
        self.assertFalse(compare_openapi(BASE, added).has_breaking_changes)
        removed = _with(lambda d: d["paths"].pop("/health"))
        self.assertTrue(compare_openapi(BASE, removed).has_breaking_changes)

    def test_to_dict_lists_every_field(self):
        candidate = _with(lambda d: d["paths"].pop("/health"))
        record = compare_openapi(BASE, candidate).changes[0].to_dict()
        self.assertEqual(record["kind"], "path_removed")
        self.assertTrue(record["breaking"])
        self.assertEqual(record["path"], "/health")
        self.assertIn("message", record)

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", BASE)
        with self.assertRaises(TypeError):
            compare_openapi(BASE, None)

    def test_malformed_schema_is_rejected(self):
        good = _spec({"/u": {"get": {"responses": {"200": _response({"type": "object"})}}}})
        bad = _spec({"/u": {"get": {"responses": {"200": _response({"type": "object", "properties": []})}}}})
        with self.assertRaises(ValueError):
            compare_openapi(good, bad)

    def test_external_ref_is_rejected(self):
        good = _spec({"/u": {"get": {"responses": {"200": _response({"type": "object"})}}}})
        bad = _spec({"/u": {"get": {"parameters": [{"$ref": "other.yaml#/x"}],
                                    "responses": {"200": _response({"type": "object"})}}}})
        with self.assertRaises(ValueError):
            compare_openapi(good, bad)


if __name__ == "__main__":
    unittest.main()
