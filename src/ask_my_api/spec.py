"""Load an OpenAPI 3.x spec and turn it into structured operations.

    info, operations = parse(load_spec("storage/openapi.json"))
    for op in operations:
        op.search_text()   # short text, for the embedding
        op.full_text()     # complete text, for the LLM
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import yaml

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
MAX_SPEC_BYTES = 20 * 1024 * 1024
URL_TIMEOUT_SECONDS = 30


class SpecError(Exception):
    """The spec cannot be loaded or is not supported."""


@dataclass
class ApiInfo:
    title: str
    version: str
    description: str = ""
    servers: list[str] = field(default_factory=list)
    security_schemes: dict[str, str] = field(default_factory=dict)

    def text(self) -> str:
        """Describe the API as a whole: name, base URLs, authentication."""
        lines = [f"API: {self.title} (version {self.version})"]
        if self.description:
            lines.append(f"Description: {self.description}")
        if self.servers:
            lines.append("Base URLs: " + ", ".join(self.servers))
        if self.security_schemes:
            lines.append("Authentication schemes:")
            lines += [f"- {name}: {desc}" for name, desc in self.security_schemes.items()]
        return "\n".join(lines)


@dataclass
class Operation:
    method: str
    path: str
    operation_id: str | None = None
    summary: str = ""
    description: str = ""
    tags: list[str] = field(default_factory=list)
    deprecated: bool = False
    security: list[str] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)
    request_body_type: str | None = None
    request_body: list[str] = field(default_factory=list)
    responses: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return f"{self.method} {self.path}"

    def search_text(self) -> str:
        """Header only (method, path, summary, description): what the embedding sees."""
        lines = [self.id]
        if self.operation_id:
            lines.append(f"Operation id: {self.operation_id}")
        if self.tags:
            lines.append("Tags: " + ", ".join(self.tags))
        if self.summary:
            lines.append(f"Summary: {self.summary}")
        if self.description:
            lines.append(f"Description: {self.description}")
        if self.deprecated:
            lines.append("Status: deprecated")
        return "\n".join(lines)

    def full_text(self) -> str:
        """Everything about the operation: what the LLM sees."""
        lines = [self.search_text()]
        if self.security:
            lines.append("Authentication: " + " or ".join(self.security))
        if self.parameters:
            lines.append("Parameters:")
            lines += self.parameters
        if self.request_body:
            lines.append(f"Request body ({self.request_body_type}):")
            lines += self.request_body
        if self.responses:
            lines.append("Responses:")
            lines += self.responses
        return "\n".join(lines)


# --------------------------------------------------------------------------- loading


def load_spec(source: str | Path) -> dict:
    """Read a spec from a local path or an http(s) URL, in JSON or YAML."""
    source = str(source)
    if source.startswith(("http://", "https://")):
        raw = _download(source)
    else:
        path = Path(source)
        if not path.is_file():
            raise SpecError(f"Spec file not found: {source}")
        if path.stat().st_size > MAX_SPEC_BYTES:
            raise SpecError(f"Spec is larger than {MAX_SPEC_BYTES // (1024 * 1024)} MB: {source}")
        raw = path.read_bytes()

    text = raw.decode("utf-8-sig")
    try:
        spec = json.loads(text)
    except json.JSONDecodeError:
        try:
            spec = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise SpecError(f"Spec is neither valid JSON nor valid YAML: {exc}") from exc

    if not isinstance(spec, dict):
        raise SpecError("Spec must be a JSON or YAML object")
    return spec


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ask-my-api"})
    try:
        with urllib.request.urlopen(request, timeout=URL_TIMEOUT_SECONDS) as response:
            raw = response.read(MAX_SPEC_BYTES + 1)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SpecError(f"Cannot download the spec from {url}: {exc}") from exc
    if len(raw) > MAX_SPEC_BYTES:
        raise SpecError(f"Spec is larger than {MAX_SPEC_BYTES // (1024 * 1024)} MB: {url}")
    return raw


def _check_version(spec: dict) -> None:
    if "swagger" in spec:
        raise SpecError(
            f"Swagger {spec['swagger']} is not supported: convert the spec to OpenAPI 3 first"
        )
    version = str(spec.get("openapi", ""))
    if not version.startswith("3."):
        raise SpecError(f"Unsupported or missing OpenAPI version: {version or 'none'}")


# --------------------------------------------------------------------------- parsing


def parse(spec: dict) -> tuple[ApiInfo, list[Operation]]:
    """Turn a spec into the API description and one Operation per method + path."""
    _check_version(spec)
    info = _parse_info(spec)

    operations = []
    for path, item in (spec.get("paths") or {}).items():
        item = _resolve(item, spec)
        shared_params = item.get("parameters", [])
        for method in HTTP_METHODS:
            if method in item:
                operations.append(_parse_operation(spec, path, method, item[method], shared_params))
    return info, operations


def _parse_info(spec: dict) -> ApiInfo:
    info = spec.get("info") or {}
    servers = [s["url"] for s in spec.get("servers", []) if isinstance(s, dict) and s.get("url")]
    schemes = _resolve((spec.get("components") or {}).get("securitySchemes") or {}, spec)
    return ApiInfo(
        title=info.get("title", "Untitled API"),
        version=str(info.get("version", "?")),
        description=info.get("description", ""),
        servers=servers,
        security_schemes={name: _describe_scheme(s) for name, s in schemes.items()},
    )


def _describe_scheme(scheme: dict) -> str:
    kind = scheme.get("type", "")
    if kind == "apiKey":
        text = f"API key in {scheme.get('in', '?')} '{scheme.get('name', '?')}'"
    elif kind == "http":
        text = f"HTTP {scheme.get('scheme', '?')}"
        if scheme.get("bearerFormat"):
            text += f" ({scheme['bearerFormat']})"
    elif kind == "oauth2":
        text = "OAuth 2"
    elif kind == "openIdConnect":
        text = f"OpenID Connect ({scheme.get('openIdConnectUrl', '?')})"
    else:
        text = kind or "unknown"
    if scheme.get("description"):
        text += f": {scheme['description']}"
    return text


def _parse_operation(spec, path, method, op, shared_params) -> Operation:
    op = _resolve(op, spec)
    operation = Operation(
        method=method.upper(),
        path=path,
        operation_id=op.get("operationId"),
        summary=op.get("summary", ""),
        description=op.get("description", ""),
        tags=list(op.get("tags", [])),
        deprecated=bool(op.get("deprecated")),
        security=_describe_security(op.get("security", spec.get("security"))),
    )

    for p in _merge_parameters(shared_params, op.get("parameters", [])):
        operation.parameters += _describe_parameter(p)

    body = _first_schema((op.get("requestBody") or {}).get("content"))
    if body:
        operation.request_body_type, schema = body
        operation.request_body = _describe_schema(schema)

    for code, response in (op.get("responses") or {}).items():
        operation.responses.append(f"- {code}: {response.get('description', '')}".rstrip())
        # only success responses are detailed: error formats are usually the
        # same everywhere and would drown the useful content
        if str(code).startswith("2"):
            found = _first_schema(response.get("content"))
            if found:
                operation.responses += _describe_schema(found[1], indent=1)

    return operation


def _describe_security(requirements) -> list[str]:
    """One entry per alternative; schemes required together are joined with '+'."""
    if requirements is None:
        return []
    alternatives = []
    for requirement in requirements:
        alternatives.append(" + ".join(requirement) if requirement else "none")
    return alternatives


def _merge_parameters(shared: list, own: list) -> list:
    """Path-level parameters, overridden by operation parameters with the same name and location."""
    merged = {(p.get("name"), p.get("in")): p for p in shared}
    merged.update({(p.get("name"), p.get("in")): p for p in own})
    return list(merged.values())


def _describe_parameter(p: dict) -> list[str]:
    schema = p.get("schema")
    if schema is None:
        found = _first_schema(p.get("content"))
        schema = found[1] if found else {}
    type_ = _type_name(schema)
    flag = "required" if p.get("required") else "optional"
    desc = f": {p['description']}" if p.get("description") else ""
    lines = [f"- {p.get('name')} [{p.get('in')}, {type_}, {flag}]{desc}"]
    # object parameter (for example pagination): detail its fields
    if "properties" in schema:
        lines += _describe_schema(schema, indent=1)
    return lines


# --------------------------------------------------------------------------- schemas


def _resolve(node, spec, seen=()):
    """Replace local $refs (#/...) with their content, without looping on cycles."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            if not ref.startswith("#/"):
                return {"x-external-ref": ref}
            if ref in seen:
                return {"x-circular-ref": ref.split("/")[-1]}
            target = spec
            for part in ref[2:].split("/"):
                key = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, dict) or key not in target:
                    raise SpecError(f"Unresolvable reference: {ref}")
                target = target[key]
            return _resolve(target, spec, seen + (ref,))
        return {k: _resolve(v, spec, seen) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(v, spec, seen) for v in node]
    return node


def _type_name(schema: dict) -> str:
    """Readable type: handles OpenAPI 3.1 type lists and 3.0 `nullable`."""
    type_ = schema.get("type")
    if isinstance(type_, list):
        name = " | ".join(map(str, type_))
    elif type_:
        name = str(type_)
    elif "properties" in schema or any(k in schema for k in ("allOf", "oneOf", "anyOf")):
        name = "object"
    elif "items" in schema:
        name = "array"
    else:
        name = ""
    if schema.get("nullable") and "null" not in name:
        name = f"{name} | null" if name else "null"
    return name


def _is_array(schema: dict) -> bool:
    type_ = schema.get("type")
    return type_ == "array" or (isinstance(type_, list) and "array" in type_)


def _describe_schema(schema, indent=0) -> list[str]:
    """Describe a JSON schema as an indented list of fields."""
    pad = "  " * indent
    if not isinstance(schema, dict):
        return []
    if "x-circular-ref" in schema:
        return [f"{pad}- (recursive: same structure as {schema['x-circular-ref']})"]
    if "x-external-ref" in schema:
        return [f"{pad}- (external reference, not included: {schema['x-external-ref']})"]

    if _is_array(schema):
        return [f"{pad}- array of:"] + _describe_schema(schema.get("items", {}), indent + 1)

    lines = []
    for key in ("allOf", "oneOf", "anyOf"):
        variants = schema.get(key, [])
        if key != "allOf" and len(variants) > 1:
            lines.append(f"{pad}- {key} (one of these shapes):")
            for variant in variants:
                lines += _describe_schema(variant, indent + 1)
        else:
            for variant in variants:
                lines += _describe_schema(variant, indent)

    required = set(schema.get("required", []))
    for name, prop in (schema.get("properties") or {}).items():
        if not isinstance(prop, dict):
            continue
        prop_type = _type_name(prop) or "any"
        if prop.get("format"):
            prop_type += f" ({prop['format']})"
        if prop.get("enum"):
            # dict.fromkeys removes duplicates and keeps the order
            prop_type += " one of " + ", ".join(dict.fromkeys(map(str, prop["enum"])))
        flag = "required" if name in required else "optional"
        desc = f": {prop['description']}" if prop.get("description") else ""
        lines.append(f"{pad}- {name} [{prop_type}, {flag}]{desc}")
        if _is_array(prop):
            lines += _describe_schema(prop.get("items", {}), indent + 1)
        elif any(k in prop for k in ("properties", "allOf", "oneOf", "anyOf", "x-circular-ref")):
            lines += _describe_schema(prop, indent + 1)

    if not lines:
        type_ = _type_name(schema)
        if type_:
            lines.append(f"{pad}- {type_}")
    return lines


def _first_schema(content) -> tuple[str, dict] | None:
    """(content type, schema) of the first media type, application/json first."""
    if not content:
        return None
    content_type = "application/json" if "application/json" in content else next(iter(content))
    schema = (content[content_type] or {}).get("schema")
    if schema is None:
        return None
    return content_type, schema
