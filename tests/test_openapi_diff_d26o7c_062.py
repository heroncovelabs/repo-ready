import copy
import unittest

from repo_ready.openapi_diff_d26o7c_062 import (
    BREAKING,
    NON_BREAKING,
    compare_specs,
)


def spec(paths):
    return {"openapi": "3.0.3", "paths": paths}


def get_op(parameters=None, responses=None):
    op = {"responses": responses if responses is not None else {"200": {}}}
    if parameters is not None:
        op["parameters"] = parameters
    return {"get": op}


def kinds(result):
    return [(c.severity, c.kind) for c in result.changes]


class TestPathAndOperationChanges(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        base = spec({"/pets": get_op()})
        result = compare_specs(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = spec({"/pets": get_op(), "/owners": get_op()})
        cand = spec({"/pets": get_op()})
        result = compare_specs(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(kinds(result), [(BREAKING, "path-removed")])
        self.assertEqual(result.changes[0].location, "/owners")

    def test_removed_method_is_breaking(self):
        base = spec({"/pets": {"get": {"responses": {}}, "post": {"responses": {}}}})
        cand = spec({"/pets": {"get": {"responses": {}}}})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "operation-removed")])
        self.assertEqual(result.changes[0].location, "POST /pets")

    def test_added_path_and_method_are_non_breaking(self):
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": get_op(), "/owners": get_op()})
        result = compare_specs(base, cand)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(kinds(result), [(NON_BREAKING, "path-added")])

    def test_removed_response_status_is_breaking(self):
        base = spec({"/pets": get_op(responses={"200": {}, "404": {}})})
        cand = spec({"/pets": get_op(responses={"200": {}})})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "response-status-removed")])
        self.assertEqual(result.changes[0].location, "GET /pets response 404")

    def test_added_response_status_is_non_breaking(self):
        base = spec({"/pets": get_op(responses={"200": {}})})
        cand = spec({"/pets": get_op(responses={"200": {}, "404": {}})})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(NON_BREAKING, "response-status-added")])
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = spec({"/pets": get_op()})
        params = [{"name": "limit", "in": "query", "required": True,
                   "schema": {"type": "integer"}}]
        cand = spec({"/pets": get_op(parameters=params)})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "parameter-added-required")])
        self.assertEqual(
            result.changes[0].location, "GET /pets parameter limit (query)"
        )

    def test_new_optional_parameter_is_non_breaking(self):
        base = spec({"/pets": get_op()})
        params = [{"name": "limit", "in": "query", "schema": {"type": "integer"}}]
        cand = spec({"/pets": get_op(parameters=params)})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(NON_BREAKING, "parameter-added-optional")])
        self.assertFalse(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        p_base = [{"name": "id", "in": "path", "required": True,
                   "schema": {"type": "string"}}]
        p_opt = [{"name": "q", "in": "query", "schema": {"type": "string"}}]
        p_req = [{"name": "q", "in": "query", "required": True,
                  "schema": {"type": "string"}}]
        base = spec({"/pets": get_op(parameters=p_opt)})
        cand = spec({"/pets": get_op(parameters=p_req)})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "parameter-became-required")])
        self.assertIsNotNone(p_base)

    def test_required_parameter_becoming_optional_is_non_breaking(self):
        base = spec({"/pets": get_op(parameters=[
            {"name": "q", "in": "query", "required": True, "schema": {}}])})
        cand = spec({"/pets": get_op(parameters=[
            {"name": "q", "in": "query", "schema": {}}])})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(NON_BREAKING, "parameter-became-optional")])

    def test_removed_parameter_is_breaking(self):
        base = spec({"/pets": get_op(parameters=[
            {"name": "q", "in": "query", "schema": {}}])})
        cand = spec({"/pets": get_op(parameters=[])})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "parameter-removed")])

    def test_same_name_in_different_location_is_a_different_parameter(self):
        base = spec({"/pets": get_op(parameters=[
            {"name": "id", "in": "query", "schema": {}}])})
        cand = spec({"/pets": get_op(parameters=[
            {"name": "id", "in": "path", "required": True, "schema": {}}])})
        result = compare_specs(base, cand)
        self.assertEqual(
            kinds(result),
            [(BREAKING, "parameter-added-required"), (BREAKING, "parameter-removed")],
        )


class TestRequestBodySchemas(unittest.TestCase):
    @staticmethod
    def body(schema, required=False):
        return {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }

    def op_with_body(self, schema, required=False):
        return spec({"/pets": {"post": {
            "requestBody": self.body(schema, required),
            "responses": {"201": {}},
        }}})

    def test_newly_required_request_field_is_breaking(self):
        base = self.op_with_body({"type": "object",
                                  "properties": {"name": {"type": "string"}}})
        cand = self.op_with_body({"type": "object",
                                  "properties": {"name": {"type": "string"}},
                                  "required": ["name"]})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "field-became-required")])
        self.assertEqual(result.changes[0].location,
                         "POST /pets requestBody.name")

    def test_additive_optional_field_is_non_breaking(self):
        base = self.op_with_body({"type": "object",
                                  "properties": {"name": {"type": "string"}}})
        cand = self.op_with_body({"type": "object",
                                  "properties": {"name": {"type": "string"},
                                                 "tag": {"type": "string"}}})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(NON_BREAKING, "field-added-optional")])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        base = self.op_with_body({"type": "object", "properties": {}})
        cand = self.op_with_body({"type": "object",
                                  "properties": {"age": {"type": "integer"}},
                                  "required": ["age"]})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "field-added-required")])

    def test_request_body_becoming_required_is_breaking(self):
        base = self.op_with_body({"type": "object"}, required=False)
        cand = self.op_with_body({"type": "object"}, required=True)
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "request-body-became-required")])

    def test_removed_request_field_is_non_breaking(self):
        base = self.op_with_body({"type": "object",
                                  "properties": {"name": {"type": "string"}}})
        cand = self.op_with_body({"type": "object", "properties": {}})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(NON_BREAKING, "field-removed")])

    def test_enum_narrowing_is_breaking(self):
        base = self.op_with_body({"type": "string", "enum": ["a", "b", "c"]})
        cand = self.op_with_body({"type": "string", "enum": ["a", "b"]})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "enum-narrowed")])
        self.assertIn("'c'", result.changes[0].message)

    def test_enum_widening_is_non_breaking(self):
        base = self.op_with_body({"type": "string", "enum": ["a"]})
        cand = self.op_with_body({"type": "string", "enum": ["a", "b"]})
        self.assertEqual(compare_specs(base, cand).changes, ())

    def test_type_change_is_breaking(self):
        base = self.op_with_body({"type": "integer"})
        cand = self.op_with_body({"type": "string"})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "type-changed")])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_field_is_breaking_with_dotted_location(self):
        def schema(required):
            inner = {"type": "object", "properties": {"zip": {"type": "string"}}}
            if required:
                inner["required"] = ["zip"]
            return {"type": "object", "properties": {"address": inner}}

        base = spec({"/u": {"post": {"requestBody": {"content": {
            "application/json": {"schema": schema(False)}}},
            "responses": {}}}})
        cand = spec({"/u": {"post": {"requestBody": {"content": {
            "application/json": {"schema": schema(True)}}},
            "responses": {}}}})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "field-became-required")])
        self.assertEqual(result.changes[0].location,
                         "POST /u requestBody.address.zip")

    def test_removed_nested_response_property_is_breaking(self):
        def resp(props):
            return {"200": {"content": {"application/json": {"schema": {
                "type": "object",
                "properties": {"owner": {"type": "object", "properties": props}},
            }}}}}

        base = spec({"/p": get_op(responses=resp(
            {"id": {"type": "integer"}, "name": {"type": "string"}}))})
        cand = spec({"/p": get_op(responses=resp({"id": {"type": "integer"}}))})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "property-removed")])
        self.assertEqual(result.changes[0].location,
                         "GET /p response 200.owner.name")

    def test_array_items_are_compared(self):
        def body(item_type):
            return {"type": "array", "items": {"type": item_type}}

        base = spec({"/l": {"post": {"requestBody": {"content": {
            "application/json": {"schema": body("integer")}}}, "responses": {}}}})
        cand = spec({"/l": {"post": {"requestBody": {"content": {
            "application/json": {"schema": body("string")}}}, "responses": {}}}})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(BREAKING, "type-changed")])
        self.assertEqual(result.changes[0].location, "POST /l requestBody[]")


class TestResponseSchemas(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        def resp(props):
            return {"200": {"content": {"application/json": {"schema": {
                "type": "object", "properties": props}}}}}

        base = spec({"/pets": get_op(responses=resp(
            {"id": {"type": "integer"}, "name": {"type": "string"}}))})
        cand = spec({"/pets": get_op(responses=resp({"id": {"type": "integer"}}))})
        result = compare_specs(base, cand)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(kinds(result), [(BREAKING, "property-removed")])
        self.assertEqual(result.changes[0].location, "GET /pets response 200.name")

    def test_added_response_property_is_non_breaking(self):
        def resp(props):
            return {"200": {"content": {"application/json": {"schema": {
                "type": "object", "properties": props}}}}}

        base = spec({"/pets": get_op(responses=resp({"id": {"type": "integer"}}))})
        cand = spec({"/pets": get_op(responses=resp(
            {"id": {"type": "integer"}, "name": {"type": "string"}}))})
        result = compare_specs(base, cand)
        self.assertEqual(kinds(result), [(NON_BREAKING, "field-added-optional")])
        self.assertFalse(result.has_breaking_changes)


class TestOutputAndValidation(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        base = spec({"/b": get_op(), "/a": get_op()})
        cand = spec({"/c": get_op()})
        first = compare_specs(base, cand)
        second = compare_specs(base, cand)
        self.assertEqual(first, second)
        self.assertEqual(
            [c.location for c in first.changes], ["/a", "/b", "/c"]
        )
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertEqual(len(first.non_breaking_changes), 1)

    def test_empty_paths_are_valid(self):
        result = compare_specs(spec({}), spec({}))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removing_everything_is_breaking(self):
        result = compare_specs(spec({"/a": get_op()}), spec({}))
        self.assertTrue(result.has_breaking_changes)

    def test_non_mapping_spec_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_specs(None, spec({}))
        with self.assertRaises(TypeError):
            compare_specs(spec({}), ["paths"])

    def test_missing_or_malformed_paths_raise_value_error(self):
        with self.assertRaises(ValueError):
            compare_specs({"openapi": "3.0.0"}, spec({}))
        with self.assertRaises(ValueError):
            compare_specs(spec([]), spec({}))
        with self.assertRaises(ValueError):
            compare_specs(spec({"pets": get_op()}), spec({}))

    def test_malformed_parameter_raises_value_error(self):
        base = spec({"/p": get_op(parameters=[{"in": "query"}])})
        cand = spec({"/p": get_op()})
        with self.assertRaises(ValueError):
            compare_specs(base, cand)


class TestRequestBodyPresence(unittest.TestCase):
    @staticmethod
    def post(request_body):
        op = {"responses": {}}
        if request_body is not None:
            op["requestBody"] = request_body
        return spec({"/x": {"post": op}})

    def test_added_optional_request_body_is_non_breaking(self):
        result = compare_specs(self.post(None),
                               self.post({"required": False, "content": {}}))
        self.assertEqual(kinds(result), [(NON_BREAKING, "request-body-added-optional")])

    def test_added_required_request_body_is_breaking(self):
        result = compare_specs(self.post(None),
                               self.post({"required": True, "content": {}}))
        self.assertEqual(kinds(result), [(BREAKING, "request-body-added-required")])
        self.assertEqual(result.changes[0].location, "POST /x requestBody")

    def test_removed_request_body_is_non_breaking(self):
        result = compare_specs(self.post({"required": False, "content": {}}),
                               self.post(None))
        self.assertEqual(kinds(result), [(NON_BREAKING, "request-body-removed")])

    def test_excessive_schema_nesting_raises_value_error(self):
        schema = {"type": "string"}
        for _ in range(70):
            schema = {"type": "object", "properties": {"n": schema}}
        base = spec({"/d": {"post": {"requestBody": {"content": {
            "application/json": {"schema": schema}}}, "responses": {}}}})
        with self.assertRaises(ValueError):
            compare_specs(base, copy.deepcopy(base))


if __name__ == "__main__":
    unittest.main()
