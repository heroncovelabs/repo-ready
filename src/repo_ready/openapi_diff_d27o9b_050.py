"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a
*candidate* spec (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` with sorted :class:`OpenApiChange` records and a
``has_breaking_changes`` gate verdict.

The supported subset covers ``paths``, their HTTP operations, parameters
(path-level and operation-level, keyed by ``in`` and ``name``), JSON-like
request bodies, response status codes and response body schemas.  Schemas
are compared recursively through ``properties`` and ``items``; local
``#/components/...`` ``$ref`` pointers are resolved.

Schema changes are judged by direction.  In a request, clients send data,
so newly required fields, narrowed enums, changed types and removed fields
are breaking while new optional fields and widened enums are not.  In a
response, clients read data, so removed properties, properties that are no
longer required, widened enums and changed types are breaking while new
properties are not.

Changes are sorted by path, method, location and kind so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"

#: Schema change kinds that break clients, per direction.
_BREAKING_SCHEMA_KINDS = {
    _REQUEST: frozenset(
        {"property_removed", "required_added", "type_changed", "enum_narrowed"}
    ),
    _RESPONSE: frozenset(
        {"property_removed", "required_removed", "type_changed", "enum_widened"}
    ),
}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate specs.

    ``location`` pinpoints the change inside the operation, for example
    ``request application/json #/properties/name``; it is empty for
    endpoint-level changes.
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
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(spec: Mapping, node: object, seen: frozenset[str] = frozenset()) -> tuple[Mapping, frozenset[str]]:
    """Follow local ``$ref`` pointers; returns the target and the refs visited."""
    node = _mapping(node)
    while isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}, seen
        seen = seen | {ref}
        target: object = spec
        for token in ref[2:].split("/"):
            target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
        node = _mapping(target)
    return node, seen


def _types(schema: Mapping) -> list[str]:
    declared = schema.get("type")
    if declared is None:
        return []
    if isinstance(declared, str):
        return [declared]
    return sorted(str(name) for name in declared)


def _enum_values(schema: Mapping) -> set[str] | None:
    enum = schema.get("enum")
    return None if enum is None else {repr(value) for value in enum}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(OpenApiChange(path, method, location, kind, breaking, message))

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            base_item = _mapping(base_paths.get(path))
            candidate_item = _mapping(candidate_paths.get(path))
            for method in HTTP_METHODS:
                in_base, in_candidate = method in base_item, method in candidate_item
                label = f"{method.upper()} {path}"
                if in_base and not in_candidate:
                    self.add(path, method, "", "endpoint_removed", True, f"{label} was removed")
                elif in_candidate and not in_base:
                    self.add(path, method, "", "endpoint_added", False, f"{label} was added")
                elif in_base:
                    self.compare_operation(path, method, base_item, candidate_item)

    def compare_operation(self, path: str, method: str, base_item: Mapping, candidate_item: Mapping) -> None:
        base_op = _mapping(base_item[method])
        candidate_op = _mapping(candidate_item[method])
        self.compare_parameters(
            path, method,
            self.parameters(self.base, base_item, base_op),
            self.parameters(self.candidate, candidate_item, candidate_op),
        )
        self.compare_request_body(path, method, base_op, candidate_op)
        self.compare_responses(path, method, base_op, candidate_op)

    @staticmethod
    def parameters(spec: Mapping, item: Mapping, operation: Mapping) -> dict[str, Mapping]:
        """Return the effective parameters keyed ``in:name``; operation-level wins."""
        merged: dict[str, Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            for raw in source or ():
                parameter, _ = _resolve(spec, raw)
                if "name" in parameter:
                    merged[f"{parameter.get('in', 'query')}:{parameter['name']}"] = parameter
        return merged

    def compare_parameters(
        self, path: str, method: str, base: dict[str, Mapping], candidate: dict[str, Mapping]
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = f"parameter {key}"
            old, new = base.get(key), candidate.get(key)
            if new is None:
                self.add(path, method, location, "parameter_removed", True, f"parameter {key} was removed")
                continue
            new_required = new.get("required") is True
            if old is None:
                state = "required" if new_required else "optional"
                self.add(
                    path, method, location, "parameter_added", new_required,
                    f"{state} parameter {key} was added",
                )
                continue
            old_required = old.get("required") is True
            if new_required and not old_required:
                self.add(path, method, location, "parameter_became_required", True, f"parameter {key} is now required")
            elif old_required and not new_required:
                self.add(path, method, location, "parameter_became_optional", False, f"parameter {key} is now optional")
            self.compare_schema(path, method, location, _REQUEST, old.get("schema"), new.get("schema"), "#")

    def compare_request_body(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        old, _ = _resolve(self.base, base_op.get("requestBody"))
        new, _ = _resolve(self.candidate, candidate_op.get("requestBody"))
        old_required, new_required = old.get("required") is True, new.get("required") is True
        if new_required and not old_required:
            self.add(path, method, "request", "request_body_became_required", True, "request body is now required")
        self.compare_content(path, method, "request", _REQUEST, old, new)

    def compare_responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = _mapping(base_op.get("responses"))
        candidate_responses = _mapping(candidate_op.get("responses"))
        for status in sorted(set(map(str, base_responses)) | set(map(str, candidate_responses))):
            location = f"response {status}"
            old = self.lookup(base_responses, status)
            new = self.lookup(candidate_responses, status)
            if new is None:
                self.add(path, method, location, "response_removed", True, f"response {status} was removed")
            elif old is None:
                self.add(path, method, location, "response_added", False, f"response {status} was added")
            else:
                self.compare_content(
                    path, method, location, _RESPONSE,
                    _resolve(self.base, old)[0], _resolve(self.candidate, new)[0],
                )

    @staticmethod
    def lookup(responses: Mapping, status: str) -> object:
        for key, value in responses.items():
            if str(key) == status:
                return value
        return None

    def compare_content(
        self, path: str, method: str, prefix: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(set(old_content) | set(new_content)):
            location = f"{prefix} {media}"
            if media not in new_content:
                self.add(path, method, location, "media_type_removed", True, f"{location} was removed")
            elif media not in old_content:
                self.add(path, method, location, "media_type_added", False, f"{location} was added")
            else:
                self.compare_schema(
                    path, method, location, direction,
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    "#",
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        prefix: str,
        direction: str,
        old_raw: object,
        new_raw: object,
        pointer: str,
        seen: frozenset[str] = frozenset(),
    ) -> None:
        old, old_seen = _resolve(self.base, old_raw, seen)
        new, new_seen = _resolve(self.candidate, new_raw, seen)
        seen = old_seen | new_seen
        location = f"{prefix} {pointer}"
        breaking_kinds = _BREAKING_SCHEMA_KINDS[direction]

        def report(where: str, kind: str, message: str) -> None:
            self.add(path, method, where, kind, kind in breaking_kinds, f"{where} {message}")

        old_types, new_types = _types(old), _types(new)
        if old_types and new_types and old_types != new_types:
            report(location, "type_changed", f"type changed from {old_types} to {new_types}")

        old_enum, new_enum = _enum_values(old), _enum_values(new)
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            dropped = "all other values" if old_enum is None else ", ".join(sorted(old_enum - new_enum))
            report(location, "enum_narrowed", f"enum dropped {dropped}")
        if old_enum is not None and (new_enum is None or new_enum - old_enum):
            added = "any value" if new_enum is None else ", ".join(sorted(new_enum - old_enum))
            report(location, "enum_widened", f"enum now allows {added}")

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            child = f"{pointer}/properties/{name}"
            child_location = f"{prefix} {child}"
            if name not in new_props:
                report(child_location, "property_removed", "was removed")
                continue
            if name not in old_props:
                report(child_location, "property_added", "was added")
            else:
                self.compare_schema(
                    path, method, prefix, direction, old_props[name], new_props[name], child, seen
                )
            if name in new_required and name not in old_required:
                report(child_location, "required_added", "is now required")
            elif name in old_required and name not in new_required:
                report(child_location, "required_removed", "is no longer required")

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, prefix, direction, old["items"], new["items"], f"{pointer}/items", seen
            )


def _sort_key(change: OpenApiChange) -> tuple:
    return (change.path, HTTP_METHODS.index(change.method), change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
