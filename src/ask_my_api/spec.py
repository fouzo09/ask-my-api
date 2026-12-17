"""Convertit un fichier OpenAPI JSON en texte lisible (un bloc par opération).

Usage :
    python openapi_to_txt.py openapi.json                 -> écrit openapi.txt
    python openapi_to_txt.py openapi.json sortie.txt      -> écrit sortie.txt
"""

import json
import sys
from pathlib import Path

METHODS = ("get", "post", "put", "patch", "delete", "head", "options")
SEPARATOR = "\n" + "=" * 80 + "\n"


def resolve(node, spec, seen=()):
    """Remplace les $ref locaux (#/...) par leur contenu, sans boucler sur les cycles."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            if ref in seen:  # référence circulaire : on garde juste le nom
                return {"type": "object", "ref": ref.split("/")[-1]}
            target = spec
            for part in ref[2:].split("/"):
                target = target[part.replace("~1", "/").replace("~0", "~")]
            return resolve(target, spec, seen + (ref,))
        return {k: resolve(v, spec, seen) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve(v, spec, seen) for v in node]
    return node


def describe_schema(schema, indent=0):
    """Décrit un schéma JSON sous forme de liste de champs indentée."""
    pad = "  " * indent
    if not isinstance(schema, dict):
        return []
    lines = []
    type_ = schema.get("type", "object" if "properties" in schema else "")

    if type_ == "array":
        lines.append(f"{pad}- tableau de :")
        lines += describe_schema(schema.get("items", {}), indent + 1)
        return lines

    for key in ("allOf", "oneOf", "anyOf"):
        for sub in schema.get(key, []):
            lines += describe_schema(sub, indent)

    required = set(schema.get("required", []))
    for name, prop in schema.get("properties", {}).items():
        prop_type = prop.get("type", "object")
        if prop.get("format"):
            prop_type += f" ({prop['format']})"
        if prop.get("enum"):
            # dict.fromkeys supprime les doublons en gardant l'ordre
            prop_type += " parmi " + ", ".join(dict.fromkeys(map(str, prop["enum"])))
        flag = "requis" if name in required else "optionnel"
        desc = f" : {prop['description']}" if prop.get("description") else ""
        lines.append(f"{pad}- {name} [{prop_type}, {flag}]{desc}")
        if prop.get("type") == "array":
            lines += describe_schema(prop.get("items", {}), indent + 1)
        elif "properties" in prop or any(
            k in prop for k in ("allOf", "oneOf", "anyOf")
        ):
            lines += describe_schema(prop, indent + 1)

    if not lines and type_:
        lines.append(f"{pad}- {type_}")
    return lines


def first_schema(content):
    """Retourne le schéma du premier type de contenu (application/json en priorité)."""
    if not content:
        return None
    media = content.get("application/json") or next(iter(content.values()))
    return media.get("schema")


def operation_to_text(path, method, op, shared_params):
    lines = [f"{method.upper()} {path}"]
    if op.get("operationId"):
        lines.append(f"Identifiant : {op['operationId']}")
    if op.get("tags"):
        lines.append(f"Tags : {', '.join(op['tags'])}")
    if op.get("summary"):
        lines.append(f"Résumé : {op['summary']}")
    if op.get("description"):
        lines.append(f"Description : {op['description']}")
    if op.get("deprecated"):
        lines.append("Statut : déprécié")

    params = shared_params + op.get("parameters", [])
    if params:
        lines.append("Paramètres :")
        for p in params:
            schema = p.get("schema", {})
            type_ = schema.get("type", "object" if "properties" in schema else "")
            flag = "requis" if p.get("required") else "optionnel"
            desc = f" : {p['description']}" if p.get("description") else ""
            lines.append(f"- {p.get('name')} [{p.get('in')}, {type_}, {flag}]{desc}")
            # paramètre de type objet (ex. pagination) : on détaille ses champs
            if type_ == "object" or "properties" in schema:
                lines += describe_schema(schema, indent=1)

    body = first_schema(op.get("requestBody", {}).get("content"))
    if body:
        lines.append("Corps de la requête :")
        lines += describe_schema(body)

    if op.get("responses"):
        lines.append("Réponses :")
        for code, resp in op["responses"].items():
            lines.append(f"- {code} : {resp.get('description', '')}")
            # seules les réponses de succès (2xx) sont détaillées : le format
            # d'erreur est identique partout et noierait le contenu utile
            schema = (
                first_schema(resp.get("content")) if str(code).startswith("2") else None
            )
            if schema:
                lines += describe_schema(schema, indent=1)

    return "\n".join(lines)


def convert(spec):
    spec = resolve(spec, spec)
    info = spec.get("info", {})
    blocks = []

    header = [
        f"API : {info.get('title', 'sans titre')} (version {info.get('version', '?')})"
    ]
    if info.get("description"):
        header.append(f"Description : {info['description']}")
    blocks.append("\n".join(header))

    for path, item in spec.get("paths", {}).items():
        shared = item.get("parameters", [])
        for method in METHODS:
            if method in item:
                blocks.append(operation_to_text(path, method, item[method], shared))
    return blocks


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    source = Path(sys.argv[1])
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else source.with_suffix(".txt")

    spec = json.loads(source.read_text(encoding="utf-8"))
    blocks = convert(spec)
    target.write_text(SEPARATOR.join(blocks) + "\n", encoding="utf-8")
    print(f"{len(blocks) - 1} opérations écrites dans {target}")


if __name__ == "__main__":
    main()
