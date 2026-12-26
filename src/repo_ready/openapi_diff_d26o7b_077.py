"""Compare two OpenAPI 3.x documents (a subset) and classify every change.

Pure standard library.  :func:`compare_openapi` takes the base and the
candidate document as mappings and returns a :class:`DiffReport` holding one
:class:`Change` per difference, breaking or not, plus ``has_breaking_changes``
as the gate verdict.

Compared subset
    * paths and HTTP methods of each path item;
    * parameters (``in`` + ``name`` identity; path-level parameters merged
      with operation-level ones; path parameters are always required);
    * request bodies and their media-type schemas;
    * response status codes and their media-type schemas;
    * schema ``type``, ``enum``, ``properties``, ``required`` and ``items``,
      recursively.  ``allOf``, ``oneOf``, ``anyOf`` and ``additionalProperties``
      are not analysed.

Local ``$ref`` pointers (``#/...``) are resolved in both documents.  A
recursive schema is compared once per pair of references.

Classification
    The ``side`` of a schema is ``request`` when a client sends the value and
    ``response`` when a client reads it.  :data:`BREAKING_KINDS` maps each
    change kind to its class.  Removing any path, method, status code,
    parameter, request body, media type or schema property is breaking, as is
    a changed ``type``.  An enum that is added, or narrowed by removing values,
    is breaking on either side.  Widening an enum, or removing it, is not.
    Additive optional fields are not breaking, and neither is making a request
    field optional.  Making a response field required is not breaking, but
    making it optional is.

Output
    Changes are sorted by path, method in :data:`HTTP_METHODS` order (path
    level first), target, kind and message, so the result depends only on the
    document contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "Change",
    "DiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every change kind mapped to whether it breaks existing clients.
BREAKING_KINDS: dict[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "parameter_removed": True,
    "parameter_added": False,
    "parameter_added_required": True,
    "parameter_made_required": True,
    "parameter_made_optional": False,
    "request_body_removed": True,
    "request_body_added": False,
    "request_body_added_required": True,
    "request_body_made_required": True,
    "request_body_made_optional": False,
    "content_type_removed": True,
    "content_type_added": False,
    "response_removed": True,
    "response_added": False,
    "request_type_changed": True,
    "response_type_changed": True,
    "request_enum_added": True,
    "request_enum_narrowed": True,
    "request_enum_widened": False,
    "request_enum_removed": False,
    "response_enum_added": True,
    "response_enum_narrowed": True,
    "response_enum_widened": False,
    "response_enum_removed": False,
    "request_field_removed": True,
    "request_field_added": False,
    "request_field_added_required": True,
    "request_field_made_required": True,
    "request_field_made_optional": False,
    "response_field_removed": True,
    "response_field_added": False,
    "response_field_added_required": False,
    "response_field_made_required": False,
    "response_field_made_optional": True,
}

#: Every change kind, sorted.
CHANGE_KINDS = tuple(sorted(BREAKING_KINDS))


@dataclass(frozen=True)
class Change:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``target`` names the element that changed, for example
    ``parameter query:limit``, ``response 200 application/json`` or
    ``request body application/json.address.zip``; it is ``""`` when the
    change is about the operation or path itself.
    """

    kind: str
    breaking: bool
    path: str
    method: str
    target: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes and the gate verdict.

    ``has_breaking_changes`` is ``True`` when at least one change is breaking.
    """

    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.target,
        change.kind,
        change.message,
    )


def _mapping(node: object, label: str) -> Mapping:
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _optional_mapping(node: object, label: str) -> Mapping | None:
    return None if node is None else _mapping(node, label)


def _string_list(node: object, label: str) -> list:
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array")
    return node


def _lookup(document: Mapping, pointer: str) -> object:
    node: object = document
    for token in pointer[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"unresolved $ref {pointer!r}")
        node = node[token]
    return node


def _deref(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last pointer."""
    pointer: str | None = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        pointer = ref
        node = _lookup(document, ref)
    return node, pointer


def _enum_key(value: object) -> str:
    # JSON text keeps 1 and true apart, which plain equality does not.
    return json.dumps(value, sort_keys=True)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def _emit(self, kind: str, path: str, method: str, target: str, message: str) -> None:
        self.changes.append(
            Change(kind, BREAKING_KINDS[kind], path, method, target, message)
        )

    # Paths and operations -------------------------------------------------

    def compare(self) -> None:
        base_paths = self._paths(self.base, "base")
        cand_paths = self._paths(self.candidate, "candidate")
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._emit("path_removed", path, "", "", f"path {path} was removed")
            elif path not in base_paths:
                self._emit("path_added", path, "", "", f"path {path} was added")
            else:
                self._compare_path(path, base_paths[path], cand_paths[path])

    @staticmethod
    def _paths(document: Mapping, label: str) -> Mapping:
        paths = document.get("paths")
        if paths is None:
            return {}
        paths = _mapping(paths, f"{label}: 'paths'")
        for path, item in paths.items():
            _mapping(item, f"{label}: path item {path!r}")
        return paths

    def _compare_path(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        base_ops = self._operations(self.base, base_item, f"base {path}")
        cand_ops = self._operations(self.candidate, cand_item, f"candidate {path}")
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_ops and method not in cand_ops:
                self._emit("operation_removed", path, method, "", f"operation {route} was removed")
            elif method in cand_ops and method not in base_ops:
                self._emit("operation_added", path, method, "", f"operation {route} was added")
            elif method in base_ops:
                self._compare_operation(path, method, base_ops[method], cand_ops[method])

    def _operations(self, document: Mapping, item: Mapping, label: str) -> dict:
        shared = self._parameters(document, item.get("parameters"), label)
        operations: dict[str, tuple[Mapping, dict]] = {}
        for method in HTTP_METHODS:
            operation = item.get(method)
            if operation is None:
                continue
            operation = _mapping(operation, f"{label} {method}")
            own = self._parameters(document, operation.get("parameters"), f"{label} {method}")
            operations[method] = (operation, {**shared, **own})
        return operations

    def _parameters(self, document: Mapping, declared: object, label: str) -> dict:
        """Map ``(location, name)`` to the resolved parameter object."""
        result: dict[tuple[str, str], Mapping] = {}
        for entry in _string_list(declared, f"{label}: 'parameters'"):
            parameter, _ = _deref(document, entry)
            parameter = _mapping(parameter, f"{label}: parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
            result[(location, name)] = parameter
        return result

    @staticmethod
    def _is_required(location: str, parameter: Mapping) -> bool:
        return location == "path" or parameter.get("required") is True

    def _compare_operation(self, path: str, method: str, base_op: tuple, cand_op: tuple) -> None:
        base_object, base_params = base_op
        cand_object, cand_params = cand_op
        self._compare_parameters(path, method, base_params, cand_params)
        self._compare_request_body(path, method, base_object, cand_object)
        self._compare_responses(path, method, base_object, cand_object)

    def _compare_parameters(self, path: str, method: str, base: dict, cand: dict) -> None:
        for key in sorted(set(base) | set(cand)):
            location, name = key
            target = f"parameter {location}:{name}"
            if key not in cand:
                self._emit("parameter_removed", path, method, target,
                           f"parameter {name} ({location}) was removed")
                continue
            cand_required = self._is_required(location, cand[key])
            if key not in base:
                kind = "parameter_added_required" if cand_required else "parameter_added"
                self._emit(kind, path, method, target, f"parameter {name} ({location}) was added")
                continue
            base_required = self._is_required(location, base[key])
            if not base_required and cand_required:
                self._emit("parameter_made_required", path, method, target,
                           f"parameter {name} ({location}) became required")
            elif base_required and not cand_required:
                self._emit("parameter_made_optional", path, method, target,
                           f"parameter {name} ({location}) became optional")
            self._compare_schema(
                "request", path, method, target,
                base[key].get("schema"), cand[key].get("schema"), frozenset(),
            )

    def _compare_request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        label = f"request body of {method.upper()} {path}"
        base_body, _ = _deref(self.base, base_op.get("requestBody"))
        cand_body, _ = _deref(self.candidate, cand_op.get("requestBody"))
        base_body = _optional_mapping(base_body, f"base {label}")
        cand_body = _optional_mapping(cand_body, f"candidate {label}")
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            kind = "request_body_added_required" if cand_body.get("required") is True else "request_body_added"
            self._emit(kind, path, method, "request body", "request body was added")
            return
        if cand_body is None:
            self._emit("request_body_removed", path, method, "request body", "request body was removed")
            return
        base_required = base_body.get("required") is True
        cand_required = cand_body.get("required") is True
        if not base_required and cand_required:
            self._emit("request_body_made_required", path, method, "request body",
                       "request body became required")
        elif base_required and not cand_required:
            self._emit("request_body_made_optional", path, method, "request body",
                       "request body became optional")
        self._compare_content("request", path, method, "request body",
                              self.base, base_body, self.candidate, cand_body)

    def _compare_responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base = self._responses(self.base, base_op, f"base {path} {method}")
        cand = self._responses(self.candidate, cand_op, f"candidate {path} {method}")
        for status in sorted(set(base) | set(cand)):
            target = f"response {status}"
            if status not in cand:
                self._emit("response_removed", path, method, target, f"response {status} was removed")
            elif status not in base:
                self._emit("response_added", path, method, target, f"response {status} was added")
            else:
                self._compare_content("response", path, method, target,
                                      self.base, base[status], self.candidate, cand[status])

    def _responses(self, document: Mapping, operation: Mapping, label: str) -> dict:
        declared = _optional_mapping(operation.get("responses"), f"{label}: 'responses'") or {}
        result: dict[str, Mapping] = {}
        for status, response in declared.items():
            resolved, _ = _deref(document, response)
            result[str(status)] = _mapping(resolved, f"{label} response {status}")
        return result

    def _compare_content(self, side: str, path: str, method: str, target: str,
                         base_doc: Mapping, base_obj: Mapping,
                         cand_doc: Mapping, cand_obj: Mapping) -> None:
        base = self._media_types(base_doc, base_obj, f"base {path} {method} {target}")
        cand = self._media_types(cand_doc, cand_obj, f"candidate {path} {method} {target}")
        for media in sorted(set(base) | set(cand)):
            media_target = f"{target} {media}"
            if media not in cand:
                self._emit("content_type_removed", path, method, media_target,
                           f"{media_target} was removed")
            elif media not in base:
                self._emit("content_type_added", path, method, media_target,
                           f"{media_target} was added")
            else:
                self._compare_schema(side, path, method, media_target,
                                     base[media], cand[media], frozenset())

    @staticmethod
    def _media_types(document: Mapping, obj: Mapping, label: str) -> dict:
        """Map each media type of ``obj`` to its raw schema node."""
        content = _optional_mapping(obj.get("content"), f"{label}: 'content'") or {}
        result: dict[str, object] = {}
        for media, entry in content.items():
            resolved, _ = _deref(document, entry)
            result[media] = _mapping(resolved, f"{label} {media}").get("schema")
        return result

    # Schemas --------------------------------------------------------------

    def _compare_schema(self, side: str, path: str, method: str, target: str,
                        base_node: object, cand_node: object,
                        active: frozenset) -> None:
        old, old_ref = _deref(self.base, base_node)
        new, new_ref = _deref(self.candidate, cand_node)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if old_ref is not None or new_ref is not None:
            # Only references can form cycles, so only they need guarding.
            key = (old_ref, new_ref)
            if key in active:
                return
            active = active | {key}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self._emit(f"{side}_type_changed", path, method, target,
                       f"{target} changed type from {old_type!r} to {new_type!r}")
        self._compare_enum(side, path, method, target, old.get("enum"), new.get("enum"))

        old_props = self._properties(old, f"base {target}")
        new_props = self._properties(new, f"candidate {target}")
        old_required = set(_string_list(old.get("required"), f"base {target}: 'required'"))
        new_required = set(_string_list(new.get("required"), f"candidate {target}: 'required'"))
        for name in sorted(set(old_props) | set(new_props)):
            field = f"{target}.{name}"
            if name not in new_props:
                self._emit(f"{side}_field_removed", path, method, field,
                           f"{field} was removed")
                continue
            if name not in old_props:
                kind = f"{side}_field_added_required" if name in new_required else f"{side}_field_added"
                self._emit(kind, path, method, field, f"{field} was added")
                continue
            if name not in old_required and name in new_required:
                self._emit(f"{side}_field_made_required", path, method, field,
                           f"{field} became required")
            elif name in old_required and name not in new_required:
                self._emit(f"{side}_field_made_optional", path, method, field,
                           f"{field} became optional")
            self._compare_schema(side, path, method, field,
                                 old_props[name], new_props[name], active)

        if "items" in old and "items" in new:
            self._compare_schema(side, path, method, f"{target}[]",
                                 old["items"], new["items"], active)

    @staticmethod
    def _properties(schema: Mapping, label: str) -> Mapping:
        properties = schema.get("properties")
        if properties is None:
            return {}
        return _mapping(properties, f"{label}: 'properties'")

    def _compare_enum(self, side: str, path: str, method: str, target: str,
                      old: object, new: object) -> None:
        if old is None and new is None:
            return
        if old is None:
            self._emit(f"{side}_enum_added", path, method, target, f"{target} gained an enum")
            return
        if new is None:
            self._emit(f"{side}_enum_removed", path, method, target, f"{target} lost its enum")
            return
        old_list = _string_list(old, f"base {target}: 'enum'")
        new_list = _string_list(new, f"candidate {target}: 'enum'")
        old_keys = {_enum_key(value) for value in old_list}
        new_keys = {_enum_key(value) for value in new_list}
        removed = sorted(old_keys - new_keys)
        added = sorted(new_keys - old_keys)
        if removed:
            self._emit(f"{side}_enum_narrowed", path, method, target,
                       f"{target} dropped enum values {', '.join(removed)}")
        elif added:
            self._emit(f"{side}_enum_widened", path, method, target,
                       f"{target} gained enum values {', '.join(added)}")


def _document(node: object, label: str) -> Mapping:
    if not isinstance(node, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(node).__name__}")
    return node


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare the ``base`` and ``candidate`` OpenAPI documents.

    Args:
        base: The current document, as a mapping such as ``json.loads`` returns.
        candidate: The proposed document, in the same form.

    Returns:
        A :class:`DiffReport` with every change sorted deterministically, and
        ``has_breaking_changes`` set when any change is breaking.  Identical
        documents give no changes.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is malformed or a ``$ref`` is not a
            resolvable local pointer.
    """
    differ = _Differ(_document(base, "base"), _document(candidate, "candidate"))
    differ.compare()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return DiffReport(changes, any(change.breaking for change in changes))
