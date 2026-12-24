"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffResult` holding one :class:`ApiChange` per difference plus
a boolean :attr:`OpenApiDiffResult.has_breaking_changes` gate verdict.

The comparison covers this subset of the specification:

* operations, keyed by path and HTTP method (``endpoint_removed`` is
  breaking, ``endpoint_added`` is not);
* parameters, keyed by ``in`` and ``name`` with operation-level parameters
  overriding path-level ones (a removed parameter or a new or newly required
  one is breaking; a new optional parameter or a relaxed one is not);
* request bodies: ``required`` and each media type's schema;
* responses: status codes and each media type's schema.

Schemas are compared recursively through ``properties`` and ``items``.  In
request schemas a removed field or a new or newly required field is breaking
and a new optional field is not.  In response schemas a removed property is
breaking and an added property is not.  Everywhere, a changed ``type``, a
narrowed ``enum`` (values dropped, or an enum introduced) and a removed media
type are breaking.  Local ``$ref`` pointers (``#/...``) are resolved against
their own document; recursive schemas are walked only once per reference pair.

Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffResult",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_removed",
        "parameter_required_added",
        "request_body_required_added",
        "media_type_removed",
        "request_field_removed",
        "request_field_required_added",
        "response_property_removed",
        "response_status_removed",
        "type_changed",
        "enum_narrowed",
    }
)

_REQUEST = "request"
_RESPONSE = "response"

_Emit = Callable[[str, str, str], None]


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is upper case.  ``location`` names the changed element within
    the operation, such as ``parameters[query:limit]``,
    ``requestBody[application/json].user.name`` or
    ``responses[200][application/json].items[].id``; it is ``operation`` for
    added and removed endpoints.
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
class OpenApiDiffResult:
    """The sorted change records of :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _ref(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


class _Spec:
    def __init__(self, document: Mapping) -> None:
        self.document = document

    def resolve(self, node: object) -> Mapping:
        """Follow local ``$ref`` pointers; unresolvable nodes become ``{}``."""
        seen: set[str] = set()
        while (ref := _ref(node)) is not None:
            if not ref.startswith("#/") or ref in seen:
                return {}
            seen.add(ref)
            node = self.document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                node = node.get(token) if isinstance(node, Mapping) else None
        return node if isinstance(node, Mapping) else {}

    def operations(self) -> dict[tuple[str, str], tuple[Mapping, Mapping]]:
        """Map ``(path, METHOD)`` to its path item and operation."""
        operations = {}
        for path, item in (self.document.get("paths") or {}).items():
            item = self.resolve(item)
            for method in HTTP_METHODS:
                if isinstance(item.get(method), Mapping):
                    operations[(str(path), method.upper())] = (item, item[method])
        return operations

    def parameters(self, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameters of an operation."""
        parameters = {}
        for raw in (*(item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter = self.resolve(raw)
            if "name" in parameter:
                parameters[(str(parameter.get("in")), str(parameter["name"]))] = parameter
        return parameters


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = _Spec(base)
        self.candidate = _Spec(candidate)
        self.changes: list[ApiChange] = []

    def run(self) -> None:
        old_operations = self.base.operations()
        new_operations = self.candidate.operations()
        for path, method in sorted(old_operations.keys() - new_operations.keys()):
            self.add(path, method, "operation", "endpoint_removed", f"{method} {path} was removed")
        for path, method in sorted(new_operations.keys() - old_operations.keys()):
            self.add(path, method, "operation", "endpoint_added", f"{method} {path} was added")
        for path, method in sorted(old_operations.keys() & new_operations.keys()):

            def emit(location: str, kind: str, message: str, path: str = path, method: str = method) -> None:
                self.add(path, method, location, kind, f"{method} {path}: {message}")

            self.compare_operation(old_operations[(path, method)], new_operations[(path, method)], emit)

    def add(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, kind in BREAKING_KINDS, message))

    def compare_operation(self, old: tuple[Mapping, Mapping], new: tuple[Mapping, Mapping], emit: _Emit) -> None:
        self.compare_parameters(self.base.parameters(*old), self.candidate.parameters(*new), emit)
        self.compare_request_body(old[1], new[1], emit)
        self.compare_responses(old[1], new[1], emit)

    def compare_parameters(
        self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping], emit: _Emit
    ) -> None:
        for key in sorted(old.keys() - new.keys()):
            location = "parameters[{}:{}]".format(*key)
            emit(location, "parameter_removed", f"{location} was removed")
        for key in sorted(new.keys() - old.keys()):
            location = "parameters[{}:{}]".format(*key)
            if new[key].get("required") is True:
                emit(location, "parameter_required_added", f"required {location} was added")
            else:
                emit(location, "parameter_added", f"optional {location} was added")
        for key in sorted(old.keys() & new.keys()):
            location = "parameters[{}:{}]".format(*key)
            was_required = old[key].get("required") is True
            is_required = new[key].get("required") is True
            if is_required and not was_required:
                emit(location, "parameter_required_added", f"{location} is now required")
            elif was_required and not is_required:
                emit(location, "parameter_required_removed", f"{location} is no longer required")
            self.compare_schema(old[key].get("schema"), new[key].get("schema"), location, _REQUEST, emit)

    def compare_request_body(self, old: Mapping, new: Mapping, emit: _Emit) -> None:
        old_body = self.base.resolve(old.get("requestBody"))
        new_body = self.candidate.resolve(new.get("requestBody"))
        if new_body.get("required") is True and old_body.get("required") is not True:
            emit("requestBody", "request_body_required_added", "requestBody is now required")
        self.compare_content(old_body, new_body, "requestBody", _REQUEST, emit)

    def compare_responses(self, old: Mapping, new: Mapping, emit: _Emit) -> None:
        old_responses = {str(code): response for code, response in (old.get("responses") or {}).items()}
        new_responses = {str(code): response for code, response in (new.get("responses") or {}).items()}
        for code in sorted(old_responses.keys() - new_responses.keys()):
            emit(f"responses[{code}]", "response_status_removed", f"response {code} was removed")
        for code in sorted(new_responses.keys() - old_responses.keys()):
            emit(f"responses[{code}]", "response_status_added", f"response {code} was added")
        for code in sorted(old_responses.keys() & new_responses.keys()):
            self.compare_content(
                self.base.resolve(old_responses[code]),
                self.candidate.resolve(new_responses[code]),
                f"responses[{code}]",
                _RESPONSE,
                emit,
            )

    def compare_content(self, old: Mapping, new: Mapping, location: str, direction: str, emit: _Emit) -> None:
        old_content = old.get("content") or {}
        new_content = new.get("content") or {}
        for media in sorted(old_content.keys() - new_content.keys()):
            emit(f"{location}[{media}]", "media_type_removed", f"{location} no longer supports {media}")
        for media in sorted(new_content.keys() - old_content.keys()):
            emit(f"{location}[{media}]", "media_type_added", f"{location} now supports {media}")
        for media in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                (old_content[media] or {}).get("schema"),
                (new_content[media] or {}).get("schema"),
                f"{location}[{media}]",
                direction,
                emit,
            )

    def compare_schema(
        self,
        old_node: object,
        new_node: object,
        location: str,
        direction: str,
        emit: _Emit,
        active: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref(old_node), _ref(new_node))
        if refs != (None, None):
            if refs in active:
                return
            active = active | {refs}
        old = self.base.resolve(old_node)
        new = self.candidate.resolve(new_node)

        old_type, new_type = old.get("type"), new.get("type")
        if old_type != new_type:
            emit(location, "type_changed", f"{location} type changed from {old_type!r} to {new_type!r}")
            return
        self.compare_enum(old, new, location, emit)
        self.compare_properties(old, new, location, direction, emit, active)
        if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
            self.compare_schema(old["items"], new["items"], f"{location}[]", direction, emit, active)

    def compare_enum(self, old: Mapping, new: Mapping, location: str, emit: _Emit) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if old_enum is None:
            emit(location, "enum_narrowed", f"{location} is now restricted to an enum")
            return
        if new_enum is None:
            emit(location, "enum_widened", f"{location} is no longer restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            emit(location, "enum_narrowed", f"{location} enum dropped {', '.join(sorted(old_values - new_values))}")
        if new_values - old_values:
            emit(location, "enum_widened", f"{location} enum added {', '.join(sorted(new_values - old_values))}")

    def compare_properties(
        self,
        old: Mapping,
        new: Mapping,
        location: str,
        direction: str,
        emit: _Emit,
        active: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        kept = old_properties.keys() & new_properties.keys()

        for name in sorted(old_properties.keys() - new_properties.keys()):
            kind = "request_field_removed" if direction == _REQUEST else "response_property_removed"
            emit(f"{location}.{name}", kind, f"{location}.{name} was removed")
        for name in sorted(new_properties.keys() - old_properties.keys()):
            field = f"{location}.{name}"
            if direction == _RESPONSE:
                emit(field, "response_property_added", f"{field} was added")
            elif name in new_required:
                emit(field, "request_field_required_added", f"required {field} was added")
            else:
                emit(field, "request_field_added", f"optional {field} was added")
        if direction == _REQUEST:
            for name in sorted((new_required - old_required) & kept):
                emit(f"{location}.{name}", "request_field_required_added", f"{location}.{name} is now required")
            for name in sorted((old_required - new_required) & kept):
                emit(
                    f"{location}.{name}",
                    "request_field_required_removed",
                    f"{location}.{name} is no longer required",
                )
        for name in sorted(kept):
            self.compare_schema(
                old_properties[name], new_properties[name], f"{location}.{name}", direction, emit, active
            )


def _sort_key(change: ApiChange) -> tuple[str, ...]:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffResult:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A result whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        breaks existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return OpenApiDiffResult(tuple(sorted(differ.changes, key=_sort_key)))
