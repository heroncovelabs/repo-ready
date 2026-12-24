"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiff`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and their HTTP methods: a removed path or operation is breaking,
  an added one is not.
* ``parameters`` (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a removed parameter, an added required parameter and a parameter
  that became required are breaking; an added optional parameter is not.
* ``requestBody`` content schemas: a removed property, a newly required
  property (added or existing) and a narrowed enum are breaking; an added
  optional property is not.
* ``responses``: a removed status code, media type or property, a property
  that is no longer required and a narrowed enum are breaking; added status
  codes and properties are not.

Schemas are compared recursively through ``properties`` and ``items``, with
local ``$ref`` pointers (``#/components/...``) followed and reference cycles
cut off.  A changed ``type`` is always breaking.

Each change's ``location`` names the element inside the operation, such as
``parameters[query:limit]``, ``requestBody[application/json].user.name`` or
``responses[200][application/json].items[].id``.  Changes are sorted by path,
method, location and kind, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is empty for path-level changes and ``location`` is empty for
    changes to a whole path or operation.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _lookup(document: Mapping, ref: str) -> object:
    """Return the target of a local ``$ref``, or ``{}`` when it does not resolve."""
    if not ref.startswith("#/"):
        return {}
    target: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(target, Mapping) or token not in target:
            return {}
        target = target[token]
    return target


def _deref(document: Mapping, node: object, stack: frozenset[str]) -> tuple[Mapping | None, frozenset[str]]:
    """Follow ``$ref`` chains; return ``None`` when a ref is already on ``stack``."""
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in stack:
            return None, stack
        stack = stack | {ref}
        node = _lookup(document, ref)
    return _mapping(node), stack


def _is_required_parameter(parameter: Mapping) -> bool:
    return parameter.get("required") is True or parameter.get("in") == "path"


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, op: tuple[str, str], location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(op[0], op[1], location, kind, breaking, message))

    def resolve_pair(self, old: object, new: object) -> tuple[Mapping, Mapping]:
        return _deref(self.base, old, frozenset())[0] or {}, _deref(self.candidate, new, frozenset())[0] or {}

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            if path not in new_paths:
                self.add((path, ""), "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add((path, ""), "", "path_added", False, f"path {path} was added")
            else:
                self.compare_path_item(path, *self.resolve_pair(old_paths[path], new_paths[path]))

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            op = (path, method)
            if method in old_item and method not in new_item:
                self.add(op, "", "method_removed", True, f"{method.upper()} {path} was removed")
            elif method in new_item and method not in old_item:
                self.add(op, "", "method_added", False, f"{method.upper()} {path} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.compare_parameters(
                    op,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(op, old_op, new_op)
                self.compare_responses(op, old_op, new_op)

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters, the latter winning."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _deref(document, raw, frozenset())[0] or {}
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self,
        op: tuple[str, str],
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(old) | set(new)):
            location = f"parameters[{key[0]}:{key[1]}]"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(op, location, "parameter_removed", True, f"{label} was removed")
            elif key not in old:
                required = _is_required_parameter(new[key])
                state = "required" if required else "optional"
                self.add(op, location, "parameter_added", required, f"{state} {label} was added")
            else:
                was, now = _is_required_parameter(old[key]), _is_required_parameter(new[key])
                if now and not was:
                    self.add(op, location, "parameter_became_required", True, f"{label} is now required")
                elif was and not now:
                    self.add(op, location, "parameter_became_optional", False, f"{label} is no longer required")
                self.compare_schema(op, location, old[key].get("schema"), new[key].get("schema"), _REQUEST)

    def compare_request_body(self, op: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        if "requestBody" not in old_op and "requestBody" not in new_op:
            return
        old_body, new_body = self.resolve_pair(old_op.get("requestBody"), new_op.get("requestBody"))
        if "requestBody" not in new_op:
            self.add(op, "requestBody", "request_body_removed", True, "request body was removed")
        elif "requestBody" not in old_op:
            required = new_body.get("required") is True
            state = "required" if required else "optional"
            self.add(op, "requestBody", "request_body_added", required, f"{state} request body was added")
        else:
            if new_body.get("required") is True and old_body.get("required") is not True:
                self.add(op, "requestBody", "request_body_became_required", True, "request body is now required")
            self.compare_content(op, "requestBody", old_body, new_body, _REQUEST)

    def compare_responses(self, op: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(status): value for status, value in _mapping(old_op.get("responses")).items()}
        new_responses = {str(status): value for status, value in _mapping(new_op.get("responses")).items()}
        for status in sorted(set(old_responses) | set(new_responses)):
            location = f"responses[{status}]"
            if status not in new_responses:
                self.add(op, location, "response_removed", True, f"response {status} was removed")
            elif status not in old_responses:
                self.add(op, location, "response_added", False, f"response {status} was added")
            else:
                old_response, new_response = self.resolve_pair(old_responses[status], new_responses[status])
                self.compare_content(op, location, old_response, new_response, _RESPONSE)

    def compare_content(self, op: tuple[str, str], prefix: str, old: Mapping, new: Mapping, direction: str) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            location = f"{prefix}[{media_type}]"
            if media_type not in new_content:
                self.add(op, location, "media_type_removed", True, f"media type {media_type} was removed")
            elif media_type not in old_content:
                self.add(op, location, "media_type_added", False, f"media type {media_type} was added")
            else:
                self.compare_schema(
                    op,
                    location,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    direction,
                )

    def compare_schema(
        self,
        op: tuple[str, str],
        location: str,
        old: object,
        new: object,
        direction: str,
        old_stack: frozenset[str] = frozenset(),
        new_stack: frozenset[str] = frozenset(),
    ) -> None:
        if old is None or new is None:
            return
        old_schema, old_stack = _deref(self.base, old, old_stack)
        new_schema, new_stack = _deref(self.candidate, new, new_stack)
        if old_schema is None or new_schema is None:
            return
        self.compare_type(op, location, old_schema, new_schema)
        self.compare_enum(op, location, old_schema, new_schema)
        self.compare_properties(op, location, old_schema, new_schema, direction, old_stack, new_stack)
        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                op, f"{location}.items[]", old_schema["items"], new_schema["items"], direction, old_stack, new_stack
            )

    def compare_type(self, op: tuple[str, str], location: str, old: Mapping, new: Mapping) -> None:
        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add(op, location, "type_changed", True, f"{location} type changed from {old['type']} to {new['type']}")

    def compare_enum(self, op: tuple[str, str], location: str, old: Mapping, new: Mapping) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if not isinstance(new_enum, list):
            return
        if not isinstance(old_enum, list):
            self.add(op, location, "enum_narrowed", True, f"{location} is now restricted to {new_enum}")
            return
        dropped = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if dropped:
            self.add(op, location, "enum_narrowed", True, f"{location} enum no longer allows {dropped}")
        if added:
            self.add(op, location, "enum_widened", False, f"{location} enum now allows {added}")

    def compare_properties(
        self,
        op: tuple[str, str],
        location: str,
        old: Mapping,
        new: Mapping,
        direction: str,
        old_stack: frozenset[str],
        new_stack: frozenset[str],
    ) -> None:
        request = direction == _REQUEST
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(set(old_properties) | set(new_properties)):
            child = f"{location}.{name}"
            if name not in new_properties:
                self.add(op, child, "property_removed", True, f"{direction} property {child} was removed")
            elif name not in old_properties:
                required = name in new_required
                state = "required" if required else "optional"
                self.add(
                    op, child, "property_added", request and required,
                    f"{state} {direction} property {child} was added",
                )
            else:
                was, now = name in old_required, name in new_required
                if now and not was:
                    self.add(op, child, "property_became_required", request, f"{direction} property {child} is now required")
                elif was and not now:
                    self.add(
                        op, child, "property_became_optional", not request,
                        f"{direction} property {child} is no longer required",
                    )
                self.compare_schema(
                    op, child, old_properties[name], new_properties[name], direction, old_stack, new_stack
                )


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind and whose ``has_breaking_changes`` is ``True`` when
        any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
