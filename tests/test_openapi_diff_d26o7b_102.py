import copy
import unittest

from repo_ready.openapi_diff_d26o7b_102 import (
    BREAKING,
    NON_BREAKING,
    diff_openapi,
)


def doc(paths=None, components=None):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        out["components"] = components
    return out


def op(**extra):
    base = {"responses": {"200": {"description": "ok"}}}
    base.update(extra)
    return base


def get_users(**extra):
    return {"get": op(**extra)}


def kinds(result):
    return [(c.kind, c.severity) for c in result.changes]


def only(result):
    """Return the single change, asserting there is exactly one."""
    assert len(result.changes) == 1, [c.message for c in result.changes]
    return result.changes[0]


def body(schema, required=None):
    rb = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        rb["required"] = required
    return rb


class IdenticalAndBasicTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        d = doc({"/users": get_users()})
        result = diff_openapi(d, copy.deepcopy(d))
        self.assertEqual(result.changes, ())
        self.assertIs(result.has_breaking_changes, False)

    def test_non_mapping_input_is_rejected(self):
        with self.assertRaises(TypeError):
            diff_openapi("{}", doc())

    def test_result_to_dict_is_serialisable(self):
        d1 = doc({"/a": get_users()})
        d2 = doc({})
        out = diff_openapi(d1, d2).to_dict()
        self.assertIs(out["has_breaking_changes"], True)
        self.assertEqual(out["changes"][0]["kind"], "path_removed")


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        result = diff_openapi(doc({"/users": get_users()}), doc({}))
        change = only(result)
        self.assertEqual((change.kind, change.severity, change.path), ("path_removed", BREAKING, "/users"))
        self.assertIsNone(change.method)
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = doc({"/users": {"get": op(), "delete": op()}})
        cand = doc({"/users": {"get": op()}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.method), ("operation_removed", BREAKING, "delete"))

    def test_removed_status_code_is_breaking(self):
        base = doc({"/u": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = doc({"/u": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.name), ("response_status_removed", BREAKING, "404"))

    def test_removed_response_media_type_is_breaking(self):
        def resp(media):
            return doc({"/u": {"get": {"responses": {"200": {"content": {media: {"schema": {"type": "object"}}}}}}}})
        result = diff_openapi(resp("application/json"), resp("application/xml"))
        self.assertEqual(
            [(c.kind, c.severity, c.name) for c in result.changes],
            [
                ("response_media_type_removed", BREAKING, "200:application/json"),
                ("response_media_type_added", NON_BREAKING, "200:application/xml"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        def resp(props):
            return doc({"/u": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"type": "object", "properties": props}}}}}}}})
        base = resp({"id": {"type": "integer"}, "name": {"type": "string"}})
        cand = resp({"id": {"type": "integer"}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.name), ("response_property_removed", BREAKING, "200:application/json:name"))

    def test_removed_request_field_is_non_breaking(self):
        def req(props):
            return doc({"/u": {"post": op(requestBody=body({"type": "object", "properties": props}))}})
        change = only(diff_openapi(req({"a": {"type": "string"}, "b": {"type": "string"}}), req({"a": {"type": "string"}})))
        self.assertEqual((change.kind, change.severity), ("request_field_removed", NON_BREAKING))

    def test_removed_optional_parameter_is_non_breaking(self):
        base = doc({"/u": get_users(parameters=[{"name": "q", "in": "query"}])})
        cand = doc({"/u": get_users()})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_removed", NON_BREAKING))


class RequiredParameterTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = doc({"/u": get_users()})
        cand = doc({"/u": get_users(parameters=[{"name": "tenant", "in": "header", "required": True}])})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.name, change.location),
                         ("parameter_added_required", BREAKING, "tenant", "header"))

    def test_new_optional_parameter_is_non_breaking(self):
        base = doc({"/u": get_users()})
        cand = doc({"/u": get_users(parameters=[{"name": "limit", "in": "query"}])})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_added_optional", NON_BREAKING))

    def test_optional_parameter_becoming_required_is_breaking(self):
        base = doc({"/u": get_users(parameters=[{"name": "q", "in": "query"}])})
        cand = doc({"/u": get_users(parameters=[{"name": "q", "in": "query", "required": True}])})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_became_required", BREAKING))

    def test_required_parameter_becoming_optional_is_non_breaking(self):
        base = doc({"/u": get_users(parameters=[{"name": "q", "in": "query", "required": True}])})
        cand = doc({"/u": get_users(parameters=[{"name": "q", "in": "query"}])})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_became_optional", NON_BREAKING))

    def test_path_parameter_without_required_flag_counts_as_required(self):
        base = doc({"/u/{id}": {"get": op(parameters=[{"name": "id", "in": "path", "required": True}])}})
        cand = doc({"/u/{id}": {"get": op(parameters=[{"name": "id", "in": "path"}])}})
        self.assertEqual(diff_openapi(base, cand).changes, ())

    def test_path_level_parameters_apply_to_each_method(self):
        base = doc({"/u": {"get": op(), "post": op()}})
        cand = doc({"/u": {
            "parameters": [{"name": "k", "in": "header", "required": True}],
            "get": op(), "post": op(),
        }})
        result = diff_openapi(base, cand)
        self.assertEqual([c.method for c in result.changes], ["get", "post"])
        self.assertTrue(all(c.kind == "parameter_added_required" for c in result.changes))

    def test_parameter_ref_is_resolved(self):
        comps = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True}}}
        base = doc({"/u": get_users()}, components=comps)
        cand = doc({"/u": get_users(parameters=[{"$ref": "#/components/parameters/Limit"}])}, components=comps)
        change = only(diff_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added_required")


class RequestBodyTests(unittest.TestCase):
    def test_request_body_added_required_is_breaking(self):
        base = doc({"/u": {"post": op()}})
        cand = doc({"/u": {"post": op(requestBody=body({"type": "object"}, required=True))}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("request_body_added_required", BREAKING)])

    def test_request_body_added_optional_is_non_breaking(self):
        base = doc({"/u": {"post": op()}})
        cand = doc({"/u": {"post": op(requestBody=body({"type": "object"}))}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("request_body_added_optional", NON_BREAKING)])

    def test_request_body_became_required_is_breaking(self):
        base = doc({"/u": {"post": op(requestBody=body({"type": "object"}, required=False))}})
        cand = doc({"/u": {"post": op(requestBody=body({"type": "object"}, required=True))}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("request_body_became_required", BREAKING)])

    def test_request_body_became_optional_is_non_breaking(self):
        base = doc({"/u": {"post": op(requestBody=body({"type": "object"}, required=True))}})
        cand = doc({"/u": {"post": op(requestBody=body({"type": "object"}))}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("request_body_became_optional", NON_BREAKING)])

    def test_request_body_removed_is_non_breaking(self):
        base = doc({"/u": {"post": op(requestBody=body({"type": "object"}))}})
        cand = doc({"/u": {"post": op()}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("request_body_removed", NON_BREAKING)])

    def test_request_media_type_removed_is_breaking(self):
        base = doc({"/u": {"post": op(requestBody={"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}})}})
        cand = doc({"/u": {"post": op(requestBody=body({"type": "object"}))}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("request_media_type_removed", BREAKING)])


class SchemaTests(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        base = doc({"/u": {"post": op(requestBody=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        cand = doc({"/u": {"post": op(requestBody=body({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["b"]}))}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.name),
                         ("request_field_added_required", BREAKING, "application/json:b"))

    def test_existing_request_field_becoming_required_is_breaking(self):
        base = doc({"/u": {"post": op(requestBody=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        cand = doc({"/u": {"post": op(requestBody=body({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}))}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("request_field_became_required", BREAKING)])

    def test_additive_optional_request_field_is_non_breaking(self):
        base = doc({"/u": {"post": op(requestBody=body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        cand = doc({"/u": {"post": op(requestBody=body({
            "type": "object", "properties": {"a": {"type": "string"}, "note": {"type": "string"}}}))}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_field_added_optional", NON_BREAKING))

    def test_additive_optional_response_property_is_non_breaking(self):
        def resp(props):
            return doc({"/u": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"type": "object", "properties": props}}}}}}}})
        base = resp({"id": {"type": "integer"}})
        cand = resp({"id": {"type": "integer"}, "extra": {"type": "string"}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("response_property_added", NON_BREAKING))

    def test_nested_required_field_is_breaking(self):
        def req(address_schema):
            return doc({"/u": {"post": op(requestBody=body({
                "type": "object",
                "properties": {"address": address_schema}}))}})
        base = req({"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}})
        cand = req({"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
                    "required": ["zip"]})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.name),
                         ("request_field_became_required", BREAKING, "application/json:address.zip"))

    def test_nested_removed_response_property_in_array_items_is_breaking(self):
        def resp(item_props):
            return doc({"/u": {"get": {"responses": {"200": {"content": {"application/json": {"schema": {
                "type": "array",
                "items": {"type": "object", "properties": item_props}}}}}}}}})
        base = resp({"id": {"type": "integer"}, "owner": {"type": "object", "properties": {
            "name": {"type": "string"}, "email": {"type": "string"}}}})
        cand = resp({"id": {"type": "integer"}, "owner": {"type": "object", "properties": {
            "name": {"type": "string"}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("response_property_removed", BREAKING))
        self.assertEqual(change.name, "200:application/json:[].owner.email")

    def test_recursive_schema_terminates(self):
        comps = {"schemas": {"Node": {"type": "object", "properties": {
            "value": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}}}
        base = doc({"/n": {"post": op(requestBody=body({"$ref": "#/components/schemas/Node"}))}}, components=comps)
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "integer"}
        result = diff_openapi(base, cand)
        self.assertEqual(kinds(result), [("type_changed", BREAKING)])

    def test_type_change_is_breaking(self):
        base = doc({"/u": {"post": op(requestBody=body({"type": "object", "properties": {"n": {"type": "string"}}}))}})
        cand = doc({"/u": {"post": op(requestBody=body({"type": "object", "properties": {"n": {"type": "integer"}}}))}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("type_changed", BREAKING)])


class EnumTests(unittest.TestCase):
    def _req_enum(self, values):
        schema = {"type": "string"} if values is None else {"type": "string", "enum": values}
        return doc({"/u": {"post": op(requestBody=body({"type": "object", "properties": {"s": schema}}))}})

    def _resp_enum(self, values):
        schema = {"type": "string"} if values is None else {"type": "string", "enum": values}
        return doc({"/u": {"get": {"responses": {"200": {"content": {"application/json": {"schema": {
            "type": "object", "properties": {"s": schema}}}}}}}}})

    def test_request_enum_value_removed_is_breaking(self):
        change = only(diff_openapi(self._req_enum(["a", "b"]), self._req_enum(["a"])))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_request_enum_value_added_is_non_breaking(self):
        change = only(diff_openapi(self._req_enum(["a"]), self._req_enum(["a", "b"])))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))

    def test_request_enum_removed_altogether_is_non_breaking(self):
        change = only(diff_openapi(self._req_enum(["a"]), self._req_enum(None)))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))

    def test_request_enum_introduced_on_field_without_one_is_breaking(self):
        change = only(diff_openapi(self._req_enum(None), self._req_enum(["a"])))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_enum_introduced_on_parameter_without_one_is_breaking(self):
        base = doc({"/u": get_users(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])})
        cand = doc({"/u": get_users(parameters=[{"name": "sort", "in": "query", "schema": {
            "type": "string", "enum": ["asc", "desc"]}}])})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location, change.name),
                         ("enum_narrowed", BREAKING, "query", "sort"))

    def test_parameter_enum_value_added_is_non_breaking(self):
        base = doc({"/u": get_users(parameters=[{"name": "sort", "in": "query", "schema": {
            "type": "string", "enum": ["asc"]}}])})
        cand = doc({"/u": get_users(parameters=[{"name": "sort", "in": "query", "schema": {
            "type": "string", "enum": ["asc", "desc"]}}])})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("enum_widened", NON_BREAKING)])

    def test_response_enum_value_removed_is_breaking(self):
        change = only(diff_openapi(self._resp_enum(["a", "b"]), self._resp_enum(["a"])))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_response_enum_introduced_is_breaking(self):
        change = only(diff_openapi(self._resp_enum(None), self._resp_enum(["a"])))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_response_enum_value_added_is_non_breaking(self):
        change = only(diff_openapi(self._resp_enum(["a"]), self._resp_enum(["a", "b"])))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))

    def test_response_enum_removed_altogether_is_non_breaking(self):
        change = only(diff_openapi(self._resp_enum(["a"]), self._resp_enum(None)))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))


class AdditiveSurfaceTests(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        result = diff_openapi(doc({}), doc({"/new": get_users()}))
        self.assertEqual(kinds(result), [("path_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = doc({"/u": {"get": op()}})
        cand = doc({"/u": {"get": op(), "post": op()}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.method), ("operation_added", NON_BREAKING, "post"))

    def test_added_status_code_is_non_breaking(self):
        base = doc({"/u": {"get": op()}})
        cand = doc({"/u": {"get": {"responses": {"200": {"description": "ok"}, "202": {"description": "later"}}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.name), ("response_status_added", NON_BREAKING, "202"))

    def test_added_response_media_type_is_non_breaking(self):
        base = doc({"/u": {"get": {"responses": {"200": {"content": {"application/json": {"schema": {"type": "object"}}}}}}}})
        cand = doc({"/u": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "text/csv": {"schema": {"type": "string"}}}}}}}})
        self.assertEqual(kinds(diff_openapi(base, cand)), [("response_media_type_added", NON_BREAKING)])

    def test_added_optional_parameter_and_path_together_are_not_breaking(self):
        base = doc({"/u": get_users()})
        cand = doc({"/u": get_users(parameters=[{"name": "q", "in": "query"}]), "/v": get_users()})
        result = diff_openapi(base, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(len(result.changes), 2)


class OrderingTests(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        base = doc({
            "/z": {"get": op(), "delete": op()},
            "/a": {"get": op(), "put": op()},
        })
        cand = doc({
            "/m": {"get": op()},
            "/a": {"get": op()},
            "/z": {"get": op()},
        })
        # Same content, different insertion order in the candidate.
        reordered = doc({
            "/z": {"get": op()},
            "/a": {"get": op()},
            "/m": {"get": op()},
        })
        result = diff_openapi(base, cand)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in result.changes],
            [
                ("/a", "put", "operation_removed"),
                ("/m", None, "path_added"),
                ("/z", "delete", "operation_removed"),
            ],
        )
        self.assertEqual(result.changes, diff_openapi(base, reordered).changes)
        self.assertEqual(result.to_dict(), diff_openapi(copy.deepcopy(base), copy.deepcopy(cand)).to_dict())

    def test_gate_is_false_when_only_non_breaking(self):
        result = diff_openapi(doc({}), doc({"/n": get_users()}))
        self.assertIs(result.has_breaking_changes, False)

    def test_gate_is_true_when_any_breaking(self):
        base = doc({"/a": get_users(), "/b": get_users()})
        cand = doc({"/a": get_users()})
        result = diff_openapi(base, cand)
        self.assertIs(result.has_breaking_changes, True)
        self.assertEqual(len(result.changes), 1)


if __name__ == "__main__":
    unittest.main()
