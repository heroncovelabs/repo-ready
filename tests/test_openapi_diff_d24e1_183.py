import copy
import json
import unittest

from repo_ready.openapi_diff_d24e1_183 import (
    CHANGE_KINDS,
    OpenApiDiff,
    compare_openapi,
)


def doc(paths=None, components=None):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        out["components"] = components
    return out


def op(parameters=None, request=None, responses=None):
    out = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        out["parameters"] = parameters
    if request is not None:
        out["requestBody"] = request
    return out


def body(schema, required=None):
    out = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        out["required"] = required
    return out


def resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def kinds(diff: OpenApiDiff):
    return [(c.kind, c.breaking) for c in diff.changes]


def find(diff: OpenApiDiff, kind: str):
    return [c for c in diff.changes if c.kind == kind]


BASE = doc({"/users": {"get": op(parameters=[{"name": "limit", "in": "query", "schema": {"type": "integer"}}])}})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        diff = compare_openapi(BASE, doc({}))
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("path_removed", True)])

    def test_removed_method_is_breaking(self):
        base = doc({"/users": {"get": op(), "post": op()}})
        cand = doc({"/users": {"get": op()}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("operation_removed", True)])
        self.assertEqual(diff.changes[0].method, "post")

    def test_removed_status_code_is_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": {"description": "ok"}, "404": {"description": "nf"}})}})
        cand = doc({"/a": {"get": op(responses={"200": {"description": "ok"}})}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("response_status_removed", True)])
        self.assertEqual(diff.changes[0].status, "404")

    def test_removed_parameter_is_breaking(self):
        base = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        cand = doc({"/a": {"get": op()}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("parameter_removed", True)])

    def test_removed_request_field_is_breaking(self):
        s = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        base = doc({"/a": {"post": op(request=body(s))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_field_removed", True)])

    def test_removed_response_property_is_breaking(self):
        s = {"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}}
        s2 = {"type": "object", "properties": {"id": {"type": "integer"}}}
        base = doc({"/a": {"get": op(responses={"200": resp(s)})}})
        cand = doc({"/a": {"get": op(responses={"200": resp(s2)})}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("response_field_removed", True)])
        self.assertEqual(diff.changes[0].name, "name")


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        cand = doc({"/users": {"get": op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer"}},
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}},
        ])}})
        diff = compare_openapi(BASE, cand)
        self.assertEqual(kinds(diff), [("required_parameter_added", True)])
        self.assertEqual(diff.changes[0].name, "tenant")

    def test_optional_parameter_became_required_is_breaking(self):
        cand = doc({"/users": {"get": op(parameters=[
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}},
        ])}})
        self.assertEqual(kinds(compare_openapi(BASE, cand)), [("required_parameter_added", True)])

    def test_path_parameter_is_always_required(self):
        cand = doc({"/users/{id}": {"get": op(parameters=[{"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        self.assertEqual(kinds(compare_openapi(doc({"/users/{id}": {"get": op()}}), cand)),
                         [("required_parameter_added", True)])

    def test_new_required_request_field_is_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        cand = doc({"/a": {"post": op(request=body({
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["b"]}))}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("request_field_required", True)])
        self.assertEqual(diff.changes[0].name, "b")

    def test_optional_request_field_became_required_is_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        cand = doc({"/a": {"post": op(request=body({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_field_required", True)])

    def test_new_required_request_body_is_breaking(self):
        base = doc({"/a": {"post": op()}})
        cand = doc({"/a": {"post": op(request=body({"type": "object"}, required=True))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_body_required", True)])


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        diff = compare_openapi(BASE, doc({**BASE["paths"], "/new": {"get": op()}}))
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("path_added", False)])

    def test_added_method_is_non_breaking(self):
        cand = doc({"/users": {"get": BASE["paths"]["/users"]["get"], "delete": op()}})
        diff = compare_openapi(BASE, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("operation_added", False)])

    def test_added_status_code_is_non_breaking(self):
        base = doc({"/a": {"get": op()}})
        cand = doc({"/a": {"get": op(responses={"200": {"description": "ok"}, "202": {"description": "later"}})}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("response_status_added", False)])

    def test_added_optional_parameter_is_non_breaking(self):
        cand = doc({"/users": {"get": op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer"}},
            {"name": "sort", "in": "query", "schema": {"type": "string"}},
        ])}})
        diff = compare_openapi(BASE, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("parameter_added", False)])

    def test_added_optional_request_field_is_non_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        cand = doc({"/a": {"post": op(request=body({
            "type": "object", "properties": {"a": {"type": "string"}, "extra": {"type": "integer"}}}))}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("request_field_added", False)])

    def test_added_response_property_is_non_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {"id": {"type": "integer"}}})})}})
        cand = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {
            "id": {"type": "integer"}, "created": {"type": "string"}}})})}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("response_field_added", False)])

    def test_parameter_became_optional_is_non_breaking(self):
        base = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])}})
        cand = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("parameter_made_optional", False)])

    def test_request_field_became_optional_is_non_breaking(self):
        base = doc({"/a": {"post": op(request=body({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("request_field_made_optional", False)])

    def test_response_property_became_required_is_non_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {"id": {"type": "integer"}}})})}})
        cand = doc({"/a": {"get": op(responses={"200": resp({
            "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]})})}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("response_field_made_required", False)])

    def test_request_enum_gained_value_is_non_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}}))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue", "green"]}}}))}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("enum_widened", False)])

    def test_enum_constraint_removed_is_non_breaking(self):
        base = doc({"/a": {"get": op(parameters=[{"name": "c", "in": "query", "schema": {"type": "string", "enum": ["a"]}}])}})
        cand = doc({"/a": {"get": op(parameters=[{"name": "c", "in": "query", "schema": {"type": "string"}}])}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(kinds(diff), [("enum_widened", False)])

    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)


class TestEnumAndTypeBreaking(unittest.TestCase):
    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        cand = doc({"/users": {"get": op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer", "enum": [10, 20]}}])}})
        diff = compare_openapi(BASE, cand)
        self.assertEqual(kinds(diff), [("enum_narrowed", True)])

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"color": {"type": "string"}}}))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}}))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_narrowed", True)])

    def test_request_enum_narrowed_is_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}}))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}}))}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("enum_narrowed", True)])
        self.assertIn("blue", diff.changes[0].message)

    def test_response_enum_narrowed_is_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on", "off"]}}})})}})
        cand = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on"]}}})})}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_narrowed", True)])

    def test_response_enum_added_where_none_is_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {
            "state": {"type": "string"}}})})}})
        cand = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["on"]}}})})}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_narrowed", True)])

    def test_parameter_type_change_is_breaking(self):
        cand = doc({"/users": {"get": op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "string"}}])}})
        self.assertEqual(kinds(compare_openapi(BASE, cand)), [("type_changed", True)])

    def test_response_property_type_change_is_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {"n": {"type": "integer"}}})})}})
        cand = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {"n": {"type": "string"}}})})}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("type_changed", True)])

    def test_response_property_made_optional_is_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": resp({
            "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]})})}})
        cand = doc({"/a": {"get": op(responses={"200": resp({"type": "object", "properties": {"id": {"type": "integer"}}})})}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("response_field_made_optional", True)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_required_field_is_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}}}}}))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        "required": ["zip"]}}}))}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("request_field_required", True)])
        self.assertEqual(diff.changes[0].name, "address.zip")

    def test_nested_removed_field_in_array_items_is_breaking(self):
        base = doc({"/a": {"get": op(responses={"200": resp({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "integer"}, "tag": {"type": "string"}}}})})}})
        cand = doc({"/a": {"get": op(responses={"200": resp({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "integer"}}}})})}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("response_field_removed", True)])
        self.assertEqual(diff.changes[0].name, "[].tag")

    def test_nested_enum_narrowed_is_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"meta": {
            "type": "object", "properties": {"level": {"type": "string", "enum": ["a", "b"]}}}}}))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"meta": {
            "type": "object", "properties": {"level": {"type": "string", "enum": ["a"]}}}}}))}})
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("enum_narrowed", True)])
        self.assertEqual(diff.changes[0].name, "meta.level")

    def test_nested_additive_optional_field_is_non_breaking(self):
        base = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"meta": {
            "type": "object", "properties": {"a": {"type": "string"}}}}}))}})
        cand = doc({"/a": {"post": op(request=body({"type": "object", "properties": {"meta": {
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}}}))}})
        diff = compare_openapi(base, cand)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.changes[0].name, "meta.b")

    def test_local_ref_is_resolved(self):
        components = {"schemas": {"User": {"type": "object", "properties": {"id": {"type": "integer"}}}}}
        base = doc({"/u": {"get": op(responses={"200": resp({"$ref": "#/components/schemas/User"})})}}, components)
        cand_components = {"schemas": {"User": {"type": "object", "properties": {}}}}
        cand = doc({"/u": {"get": op(responses={"200": resp({"$ref": "#/components/schemas/User"})})}}, cand_components)
        self.assertEqual(kinds(compare_openapi(base, cand)), [("response_field_removed", True)])

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "value": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}}}
        base = doc({"/n": {"get": op(responses={"200": resp({"$ref": "#/components/schemas/Node"})})}}, components)
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["Node"]["properties"]["value"]["type"] = "integer"
        cand = doc({"/n": {"get": op(responses={"200": resp({"$ref": "#/components/schemas/Node"})})}}, cand_components)
        diff = compare_openapi(base, cand)
        self.assertEqual(kinds(diff), [("type_changed", True)])


class TestOrderingAndInput(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        base = doc({
            "/b": {"get": op(), "post": op()},
            "/a": {"get": op(responses={"200": {"description": "ok"}, "404": {"description": "nf"}})},
        })
        cand = doc({"/b": {"get": op()}, "/c": {"get": op()}})
        diff = compare_openapi(base, cand)
        paths = [c.path for c in diff.changes]
        self.assertEqual(paths, sorted(paths))
        again = compare_openapi(json.loads(json.dumps(base)), json.loads(json.dumps(cand)))
        self.assertEqual(diff, again)
        self.assertEqual(diff.to_dict(), again.to_dict())

    def test_accepts_json_text(self):
        diff = compare_openapi(json.dumps(BASE), json.dumps(doc({})))
        self.assertTrue(diff.has_breaking_changes)

    def test_rejects_swagger_2(self):
        with self.assertRaises(ValueError):
            compare_openapi({"swagger": "2.0", "paths": {}}, doc({}))

    def test_every_kind_has_a_verdict(self):
        self.assertIn(True, CHANGE_KINDS.values())
        self.assertIn(False, CHANGE_KINDS.values())


if __name__ == "__main__":
    unittest.main()
