import copy
import json
import unittest

from repo_ready.openapi_diff_d27o9a_114 import (
    BREAKING_KINDS,
    OpenApiChange,
    OpenApiComparison,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(result):
    return [change.kind for change in result.changes]


def _only(result):
    """The single change in ``result``; the test fails otherwise."""
    if len(result.changes) != 1:
        raise AssertionError(f"expected one change, got {result.changes}")
    return result.changes[0]


def _find(result, kind, subject):
    """The one change of ``kind`` about ``subject``."""
    found = [c for c in result.changes if c.kind == kind and c.subject == subject]
    if len(found) != 1:
        raise AssertionError(f"expected one {kind} for {subject!r}, got {result.changes}")
    return found[0]


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _response({"type": "array", "items": {"$ref": "#/components/schemas/User"}})},
            },
            "post": {
                "requestBody": _json_body({"$ref": "#/components/schemas/NewUser"}, required=True),
                "responses": {"201": _response({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                },
            },
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
)


def _with(mutate):
    spec = copy.deepcopy(BASE)
    mutate(spec)
    return spec


def _schema(spec, name):
    return spec["components"]["schemas"][name]


class IdenticalDocumentsTest(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_json_text_is_accepted(self):
        result = compare_openapi(json.dumps(BASE), json.dumps(BASE))
        self.assertEqual(result, OpenApiComparison(()))


class EndpointTest(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _with(lambda s: s["paths"].pop("/users/{id}"))
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.path), ("path_removed", True, "/users/{id}"))

    def test_removed_method_is_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users"].pop("post"))
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.method), ("operation_removed", True, "post"))

    def test_added_path_is_non_breaking(self):
        candidate = _with(lambda s: s["paths"].update({"/teams": {"get": {"responses": {"200": {"description": "ok"}}}}}))
        result = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), ["path_added"])
        self.assertFalse(result.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users/{id}"].update({"get": {"responses": {"200": {"description": "ok"}}}}))
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.method), ("operation_added", False, "get"))


class ParameterTest(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        def add(spec):
            spec["paths"]["/users"]["get"]["parameters"].append({"name": "org", "in": "query", "required": True})
        change = _only(compare_openapi(BASE, _with(add)))
        self.assertEqual((change.kind, change.breaking, change.subject), ("parameter_required_added", True, "parameter query:org"))

    def test_optional_parameter_became_required_is_breaking(self):
        def require(spec):
            spec["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        change = _only(compare_openapi(BASE, _with(require)))
        self.assertEqual((change.kind, change.breaking), ("parameter_required_added", True))

    def test_required_parameter_became_optional_is_non_breaking(self):
        base = _with(lambda s: s["paths"]["/users"]["get"]["parameters"][0].update(required=True))
        candidate = _with(lambda s: s["paths"]["/users"]["get"]["parameters"][0].update(required=False))
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_made_optional", False))

    def test_new_optional_and_removed_parameters_are_non_breaking(self):
        def swap(spec):
            spec["paths"]["/users"]["get"]["parameters"] = [{"name": "offset", "in": "query"}]
        result = compare_openapi(BASE, _with(swap))
        self.assertEqual(_kinds(result), ["parameter_removed", "parameter_added"])
        self.assertFalse(result.has_breaking_changes)

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        def restrict(spec):
            spec["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [10, 20]
        change = _only(compare_openapi(BASE, _with(restrict)))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_enum_narrowed", True, "parameter query:limit"))

    def test_parameter_type_change_is_breaking(self):
        def retype(spec):
            spec["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        change = _only(compare_openapi(BASE, _with(retype)))
        self.assertEqual((change.kind, change.breaking), ("request_type_changed", True))

    def test_operation_parameter_overrides_path_level(self):
        base = _with(lambda s: s["paths"]["/users/{id}"].update(parameters=[{"name": "id", "in": "path", "schema": {"type": "string"}}]))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [{"name": "id", "in": "path", "schema": {"type": "integer"}}]
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.subject), ("request_type_changed", "parameter path:id"))


class RequestBodyTest(unittest.TestCase):
    def test_request_body_that_became_required_is_breaking(self):
        base = _with(lambda s: s["paths"]["/users"]["post"].pop("requestBody"))
        candidate = _with(lambda s: s["paths"]["/users"]["post"].update(requestBody=_json_body({"type": "object"}, required=True)))
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_required_added", True))

    def test_request_body_became_optional_is_non_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users"]["post"]["requestBody"].update(required=False))
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_made_optional", False))

    def test_optional_request_body_added_is_non_breaking(self):
        base = _with(lambda s: s["paths"]["/users"]["post"].pop("requestBody"))
        candidate = _with(lambda s: s["paths"]["/users"]["post"].update(requestBody=_json_body({"type": "object"})))
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_added", False))

    def test_removed_request_body_is_non_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users"]["post"].pop("requestBody"))
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_removed", False))

    def test_removed_request_media_type_is_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users"]["post"]["requestBody"].update(content={"application/xml": {"schema": {"type": "object"}}}))
        result = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), ["request_media_type_removed", "request_media_type_added"])
        self.assertTrue(result.has_breaking_changes)


class RequestFieldTest(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        def add(spec):
            _schema(spec, "NewUser")["required"].append("email")
            _schema(spec, "NewUser")["properties"]["email"] = {"type": "string"}
        change = _only(compare_openapi(BASE, _with(add)))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_field_required_added", True, "request body application/json.email"))

    def test_optional_request_field_became_required_is_breaking(self):
        def require(spec):
            _schema(spec, "NewUser")["required"].append("tags")
        change = _only(compare_openapi(BASE, _with(require)))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_field_required_added", True, "request body application/json.tags"))

    def test_request_field_became_optional_is_non_breaking(self):
        def relax(spec):
            _schema(spec, "NewUser")["required"] = []
        change = _only(compare_openapi(BASE, _with(relax)))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_field_made_optional", False, "request body application/json.name"))

    def test_additive_optional_request_field_is_non_breaking(self):
        def add(spec):
            _schema(spec, "NewUser")["properties"]["nickname"] = {"type": "string"}
        result = compare_openapi(BASE, _with(add))
        self.assertEqual(_kinds(result), ["request_field_added"])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        def drop(spec):
            del _schema(spec, "NewUser")["properties"]["tags"]
        change = _only(compare_openapi(BASE, _with(drop)))
        self.assertEqual((change.kind, change.breaking), ("request_field_removed", False))

    def test_request_field_type_change_is_breaking(self):
        def retype(spec):
            _schema(spec, "NewUser")["properties"]["name"] = {"type": "integer"}
        change = _only(compare_openapi(BASE, _with(retype)))
        self.assertEqual((change.kind, change.breaking), ("request_type_changed", True))

    def test_request_enum_value_removed_is_breaking(self):
        def narrow(spec):
            _schema(spec, "NewUser")["properties"]["role"]["enum"] = ["admin", "member"]
        change = _only(compare_openapi(BASE, _with(narrow)))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_enum_narrowed", True, "request body application/json.role"))

    def test_request_enum_value_gained_is_non_breaking(self):
        def widen(spec):
            _schema(spec, "NewUser")["properties"]["role"]["enum"].append("owner")
        change = _only(compare_openapi(BASE, _with(widen)))
        self.assertEqual((change.kind, change.breaking), ("request_enum_widened", False))

    def test_request_enum_removed_altogether_is_non_breaking(self):
        def drop_enum(spec):
            del _schema(spec, "NewUser")["properties"]["role"]["enum"]
        change = _only(compare_openapi(BASE, _with(drop_enum)))
        self.assertEqual((change.kind, change.breaking), ("request_enum_widened", False))

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        def restrict(spec):
            _schema(spec, "NewUser")["properties"]["name"]["enum"] = ["alice"]
        change = _only(compare_openapi(BASE, _with(restrict)))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_enum_narrowed", True, "request body application/json.name"))


class ResponseTest(unittest.TestCase):
    def test_removed_response_status_is_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users"]["post"]["responses"].pop("201"))
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.subject), ("response_status_removed", True, "response 201"))

    def test_added_response_status_is_non_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users"]["post"]["responses"].update({"409": {"description": "conflict"}}))
        change = _only(compare_openapi(BASE, candidate))
        self.assertEqual((change.kind, change.breaking, change.subject), ("response_status_added", False, "response 409"))

    def test_removed_response_property_is_breaking(self):
        def drop(spec):
            del _schema(spec, "User")["properties"]["name"]
        change = _find(compare_openapi(BASE, _with(drop)), "response_property_removed", "response 201 application/json.name")
        self.assertTrue(change.breaking)

    def test_added_response_property_is_non_breaking(self):
        def add(spec):
            _schema(spec, "User")["properties"]["email"] = {"type": "string"}
        change = _find(compare_openapi(BASE, _with(add)), "response_property_added", "response 201 application/json.email")
        self.assertFalse(change.breaking)

    def test_response_property_type_change_is_breaking(self):
        def retype(spec):
            _schema(spec, "User")["properties"]["id"] = {"type": "integer"}
        change = _find(compare_openapi(BASE, _with(retype)), "response_type_changed", "response 201 application/json.id")
        self.assertTrue(change.breaking)

    def test_response_enum_value_removed_is_breaking(self):
        def narrow(spec):
            _schema(spec, "User")["properties"]["role"]["enum"] = ["admin", "member"]
        change = _find(compare_openapi(BASE, _with(narrow)), "response_enum_narrowed", "response 201 application/json.role")
        self.assertTrue(change.breaking)

    def test_response_enum_value_gained_is_non_breaking(self):
        def widen(spec):
            _schema(spec, "User")["properties"]["role"]["enum"].append("owner")
        change = _find(compare_openapi(BASE, _with(widen)), "response_enum_widened", "response 201 application/json.role")
        self.assertFalse(change.breaking)

    def test_response_enum_added_where_none_is_breaking(self):
        def restrict(spec):
            _schema(spec, "User")["properties"]["name"]["enum"] = ["alice"]
        change = _find(compare_openapi(BASE, _with(restrict)), "response_enum_narrowed", "response 201 application/json.name")
        self.assertTrue(change.breaking)

    def test_removed_response_media_type_is_breaking(self):
        candidate = _with(lambda s: s["paths"]["/users/{id}"]["delete"].update(
            responses={"204": {"description": "gone", "content": {"text/plain": {"schema": {"type": "string"}}}}}))
        base = _with(lambda s: s["paths"]["/users/{id}"]["delete"].update(
            responses={"204": {"description": "gone", "content": {"application/json": {"schema": {"type": "string"}}}}}))
        result = compare_openapi(base, candidate)
        self.assertEqual(_kinds(result), ["response_media_type_removed", "response_media_type_added"])
        self.assertTrue(result.has_breaking_changes)


class NestedSchemaTest(unittest.TestCase):
    def _with_nested(self, nested):
        base = _spec({
            "/orders": {"post": {
                "requestBody": _json_body({"type": "object", "properties": {"address": nested}}, required=True),
                "responses": {"200": _response({"type": "array", "items": {"type": "object", "properties": {"total": {"type": "number"}}}})}}}})
        return base

    def test_nested_request_field_required_is_breaking(self):
        base = self._with_nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        candidate = self._with_nested({"type": "object", "required": ["zip"], "properties": {"zip": {"type": "string"}}})
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_field_required_added", True, "request body application/json.address.zip"))

    def test_nested_optional_request_field_is_non_breaking(self):
        base = self._with_nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        candidate = self._with_nested({"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}})
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_field_added", False, "request body application/json.address.city"))

    def test_nested_enum_narrowed_is_breaking(self):
        base = self._with_nested({"type": "object", "properties": {"zip": {"type": "string", "enum": ["a", "b"]}}})
        candidate = self._with_nested({"type": "object", "properties": {"zip": {"type": "string", "enum": ["a"]}}})
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.subject), ("request_enum_narrowed", True, "request body application/json.address.zip"))

    def test_nested_response_property_removed_in_array_items_is_breaking(self):
        base = self._with_nested({"type": "string"})
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/orders"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]["properties"]["total"]
        change = _only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.subject), ("response_property_removed", True, "response 200 application/json[].total"))

    def test_recursive_schema_terminates(self):
        def tree():
            return {"components": {"schemas": {"Node": {"type": "object", "properties": {
                "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}}},
                "paths": {"/n": {"get": {"responses": {"200": _response({"$ref": "#/components/schemas/Node"})}}}}}
        base = tree()
        candidate = tree()
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = compare_openapi(base, candidate)
        self.assertEqual(_kinds(result), ["response_property_added"])


class VerdictAndOrderingTest(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        candidate = _with(lambda s: (
            s["paths"].pop("/users/{id}"),
            s["paths"]["/users"]["post"]["responses"].pop("201"),
            _schema(s, "User")["properties"].pop("name"),
        ))
        forward = compare_openapi(BASE, candidate)
        again = compare_openapi(json.dumps(BASE), json.dumps(candidate))
        self.assertEqual(forward, again)
        keys = [c.path for c in forward.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(forward.has_breaking_changes)
        self.assertEqual(len(forward.breaking_changes), len(forward.changes))

    def test_verdict_is_false_when_only_additive(self):
        def additive(spec):
            spec["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
            _schema(spec, "User")["properties"]["email"] = {"type": "string"}
        result = compare_openapi(BASE, _with(additive))
        self.assertTrue(result.changes)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking_changes, ())

    def test_to_dict_reports_verdict_and_changes(self):
        candidate = _with(lambda s: s["paths"].pop("/users/{id}"))
        data = compare_openapi(BASE, candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(compare_openapi(BASE, candidate).changes[0], OpenApiChange)

    def test_every_kind_has_a_breaking_flag(self):
        self.assertTrue(all(isinstance(value, bool) for value in BREAKING_KINDS.values()))


class InputValidationTest(unittest.TestCase):
    def test_non_object_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)

    def test_invalid_json_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_openapi("{", BASE)

    def test_external_ref_is_rejected(self):
        bad = _with(lambda s: _schema(s, "User")["properties"].update(name={"$ref": "other.yaml#/X"}))
        with self.assertRaises(ValueError):
            compare_openapi(BASE, bad)


if __name__ == "__main__":
    unittest.main()
